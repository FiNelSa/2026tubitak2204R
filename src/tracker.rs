//! Per-person state across scans: smooths emotions and decides what is worth saying.
use crate::approach::Approach;
use crate::config::{CLEAR_AFTER, CONFIRM_N, EMA_ALPHA, MIN_CONF, SIGN_AGAIN, SIGN_WAIT, UNSURE_N};
use crate::hands::Sign;
use std::collections::HashMap;

pub const EMOTIONS: [&str; 7] = ["happy", "sad", "angry", "surprise", "fear", "disgust", "neutral"];
/// Percentages in `EMOTIONS` order.
pub type Probs = [f64; 7];

/// One face in the current scan. `bbox` is x, y, w, h as fractions of the frame.
pub struct Seen {
    pub name: Option<String>,
    pub bbox: [f64; 4],
    pub area: f64,
    pub approach: Approach,
    pub sign: Option<Sign>,
}

/// Label for the camera stream. `person` stays None until the name is confirmed.
#[derive(Clone)]
pub struct Live {
    pub bbox: [f64; 4],
    pub person: Option<String>,
    /// None until a mood could be read.
    pub emotion: Option<&'static str>,
    pub sign: Option<Sign>,
    pub key: String,
    pub conf: f64,
}

/// What is worth saying about a person, the most urgent first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum News {
    Coming,
    Sign(Sign),
    /// None while the mood is unsure: then only the person is announced.
    Mood(Option<&'static str>),
}

impl News {
    /// The sound file that says it.
    pub fn sound(self) -> Option<&'static str> {
        match self {
            News::Coming => Some("geliyor"),
            News::Sign(sign) => Some(sign.sound()),
            News::Mood(emotion) => emotion,
        }
    }
}

pub struct Announcement {
    key: String,
    pub name: Option<String>,
    pub news: News,
}

pub struct Scan {
    pub live: Vec<Live>,
    pub pending: Vec<Announcement>,
}

#[derive(Default)]
struct Identity {
    ema: Option<Probs>,
    candidate: Option<usize>,
    candidate_n: u32,
    name_n: u32,
    seen_n: u32,
    last_spoken: Option<(Option<String>, Option<&'static str>)>,
    coming_spoken: bool,
    sign: Option<Sign>,
    sign_n: u32,
    /// A sign that is sure but was not said yet, and the one said last; each with when it was seen last.
    sign_due: Option<(Sign, f64)>,
    sign_spoken: Option<(Sign, f64)>,
    last_seen: f64,
    last_scan: u64,
}

#[derive(Default)]
pub struct Tracker {
    people: HashMap<String, Identity>,
    scan: u64,
}

pub fn top(p: &Probs) -> usize {
    (0..p.len()).fold(0, |best, i| if p[i] > p[best] { i } else { best })
}

impl Tracker {
    /// `seen` must be ordered left to right. `probs` gives the emotion model's answer for face i.
    pub fn scan(&mut self, now: f64, mut seen: Vec<Seen>, mut probs: impl FnMut(usize) -> Option<Probs>) -> Scan {
        self.scan += 1;
        self.people.retain(|_, p| now - p.last_seen <= CLEAR_AFTER);

        // The same name twice in one frame: only the largest face keeps it.
        let largest = |s: &Seen| seen.iter().filter(|o| o.name == s.name).all(|o| o.area <= s.area);
        let keep: Vec<bool> = seen.iter().map(largest).collect();
        for (s, keep) in seen.iter_mut().zip(keep) {
            if !keep {
                s.name = None;
            }
        }

        let mut out = Scan { live: vec![], pending: vec![] };
        let mut unknown = 0;
        for (i, s) in seen.into_iter().enumerate() {
            let key = s.name.clone().unwrap_or_else(|| {
                unknown += 1;
                format!("Bilinmiyor#{}", unknown - 1)
            });
            let p = self.people.entry(key.clone()).or_default();
            if s.name.is_some() {
                // One missed scan in between does not count against a person.
                p.name_n = if p.last_scan + 2 >= self.scan { p.name_n + 1 } else { 1 };
            }
            p.seen_n += 1;
            (p.last_seen, p.last_scan) = (now, self.scan);
            let recognised = s.name.is_some();
            let person = s.name.filter(|_| p.name_n >= CONFIRM_N);

            let raw = probs(i).filter(|_| !s.sign.is_some_and(Sign::hides_mood));
            p.ema = match (raw, p.ema) {
                (Some(raw), Some(old)) => {
                    Some(std::array::from_fn(|k| EMA_ALPHA * raw[k] + (1.0 - EMA_ALPHA) * old[k]))
                }
                (raw, old) => raw.or(old),
            };
            out.live.push(Live {
                bbox: s.bbox,
                person: person.clone(),
                emotion: p.ema.map(|e| EMOTIONS[top(&e)]),
                sign: s.sign,
                key: key.clone(),
                conf: p.ema.map_or(0.0, |e| e[top(&e)]),
            });

            // A recognised name still needs a second scan; do not call this person unknown meanwhile.
            let settled = person.is_some() || !recognised;
            // Say first that somebody is coming: a mood now would leave no time for it. Those still
            // unknown get some more scans, because from afar everybody is unknown at first.
            if s.approach != Approach::No && !p.coming_spoken {
                if s.approach == Approach::Yes && (person.is_some() || !recognised && p.seen_n >= UNSURE_N) {
                    out.pending.push(Announcement { key, name: person, news: News::Coming });
                }
                continue;
            }
            // Signs are short, so they also go before the mood.
            p.sign_n = if s.sign == p.sign { p.sign_n + 1 } else { 1 };
            p.sign = s.sign;
            p.sign_spoken = match p.sign_spoken {
                Some((said, _)) if s.sign == Some(said) => Some((said, now)),
                old => old.filter(|(_, last)| now - last <= SIGN_AGAIN),
            };
            let new = s.sign.filter(|s| p.sign_spoken.is_none_or(|(said, _)| said != *s));
            p.sign_due = match new {
                Some(sign) if p.sign_n >= CONFIRM_N => Some((sign, now)),
                _ => p.sign_due.filter(|(_, last)| now - last <= SIGN_WAIT),
            };
            if let Some((sign, _)) = p.sign_due.filter(|_| settled) {
                out.pending.push(Announcement { key, name: person, news: News::Sign(sign) });
                continue;
            }
            if new.is_some() {
                continue;
            }
            let Some(ema) = p.ema.filter(|_| raw.is_some()) else { continue };
            let t = top(&ema);
            if ema[t] < MIN_CONF {
                (p.candidate, p.candidate_n) = (None, 0);
                // Nobody is left out: without a sure mood, at least say who is there, once.
                let new = p.last_spoken.as_ref().is_none_or(|(name, _)| person.is_some() && *name != person);
                if p.seen_n >= UNSURE_N && new && settled {
                    out.pending.push(Announcement { key, name: person, news: News::Mood(None) });
                }
                continue;
            }
            p.candidate_n = if p.candidate == Some(t) { p.candidate_n + 1 } else { 1 };
            p.candidate = Some(t);
            let changed = p.last_spoken.as_ref() != Some(&(person.clone(), Some(EMOTIONS[t])));
            if p.candidate_n >= CONFIRM_N && changed && settled {
                out.pending.push(Announcement { key, name: person, news: News::Mood(Some(EMOTIONS[t])) });
            }
        }
        out.pending.sort_by_key(|a| match a.news {
            News::Coming => 0,
            News::Sign(_) => 1,
            News::Mood(_) => 2,
        });
        out
    }

    /// Call only when the announcements were really played; otherwise they are offered again.
    pub fn mark_spoken(&mut self, said: &[Announcement]) {
        for a in said {
            if let Some(p) = self.people.get_mut(&a.key) {
                match a.news {
                    News::Coming => p.coming_spoken = true,
                    News::Sign(sign) => (p.sign_due, p.sign_spoken) = (None, Some((sign, p.last_seen))),
                    News::Mood(emotion) => p.last_spoken = Some((a.name.clone(), emotion)),
                }
                // The name was said, but a mood said earlier is still no news.
                p.last_spoken.get_or_insert((a.name.clone(), None));
            }
        }
    }
}
