//! Per-person state across scans: smooths emotions and decides what is worth saying.
use crate::approach::Approach;
use crate::config::{CLEAR_AFTER, CONFIRM_N, EMA_ALPHA, MIN_CONF, UNSURE_N};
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
}

/// Label for the camera stream. `person` stays None until the name is confirmed.
#[derive(Clone)]
pub struct Live {
    pub bbox: [f64; 4],
    pub person: Option<String>,
    pub emotion: &'static str,
    pub key: String,
    pub conf: f64,
}

pub struct Announcement {
    key: String,
    pub name: Option<String>,
    /// None while the mood is unsure: then only the person is announced.
    pub emotion: Option<&'static str>,
    /// Says that the person is coming instead of the mood.
    pub coming: bool,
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
    /// `seen` must be ordered left to right. `probs` runs the emotion model for face i.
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

            let Some(raw) = probs(i) else { continue };
            let ema = match p.ema {
                None => raw,
                Some(old) => std::array::from_fn(|k| EMA_ALPHA * raw[k] + (1.0 - EMA_ALPHA) * old[k]),
            };
            p.ema = Some(ema);
            let t = top(&ema);
            let emotion = EMOTIONS[t];
            out.live.push(Live { bbox: s.bbox, person: person.clone(), emotion, key: key.clone(), conf: ema[t] });

            // A recognised name still needs a second scan; do not call this person unknown meanwhile.
            let settled = person.is_some() || !recognised;
            // Say first that somebody is coming: a mood now would leave no time for it. Those still
            // unknown get some more scans, because from afar everybody is unknown at first.
            let wait = s.approach != Approach::No && !p.coming_spoken;
            if wait && s.approach == Approach::Yes && (person.is_some() || !recognised && p.seen_n >= UNSURE_N) {
                out.pending.push(Announcement { key: key.clone(), name: person.clone(), emotion: None, coming: true });
            }
            if ema[t] < MIN_CONF {
                (p.candidate, p.candidate_n) = (None, 0);
                // Nobody is left out: without a sure mood, at least say who is there, once.
                let new = p.last_spoken.as_ref().is_none_or(|(name, _)| person.is_some() && *name != person);
                if p.seen_n >= UNSURE_N && new && settled && !wait {
                    out.pending.push(Announcement { key, name: person, emotion: None, coming: false });
                }
                continue;
            }
            p.candidate_n = if p.candidate == Some(t) { p.candidate_n + 1 } else { 1 };
            p.candidate = Some(t);
            let changed = p.last_spoken.as_ref() != Some(&(person.clone(), Some(emotion)));
            if p.candidate_n >= CONFIRM_N && changed && settled && !wait {
                out.pending.push(Announcement { key, name: person, emotion: Some(emotion), coming: false });
            }
        }
        out.pending.sort_by_key(|a| !a.coming); // the most urgent first
        out
    }

    /// Call only when the announcements were really played; otherwise they are offered again.
    pub fn mark_spoken(&mut self, said: &[Announcement]) {
        for a in said {
            if let Some(p) = self.people.get_mut(&a.key) {
                let said = (a.name.clone(), a.emotion);
                if a.coming {
                    p.coming_spoken = true;
                    p.last_spoken.get_or_insert(said); // a mood said earlier is not news again
                } else {
                    p.last_spoken = Some(said);
                }
            }
        }
    }
}
