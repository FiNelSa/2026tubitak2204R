//! Follows how far away each face is from scan to scan, to notice people who are coming closer.
//!
//! Faces are followed by place and size, not by name: from afar a person is often still unknown and
//! only gets a name on the way. The camera cannot tell who is walking, so going up to somebody who
//! stands still looks the same.
use crate::config::{COMING_DROP, COMING_FROM};
use crate::vision::Pose;

/// Seconds without a sighting after which a walk ends. One missed scan is fine.
const LOST: f64 = 2.0;
/// Seconds that are looked back.
const WINDOW: f64 = 3.0;
/// Nobody changes their distance by more metres per second: that is somebody else.
const MAX_SPEED: f64 = 2.5;
/// Smaller changes between two scans, as a share of the distance, are measuring noise.
const NOISE: f64 = 0.03;

/// One face in a scan.
#[derive(Clone)]
pub struct Spot {
    pub name: Option<String>,
    /// x, y, w, h as fractions of the frame.
    pub bbox: [f64; 4],
    pub metres: f64,
    pub pose: Pose,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Approach {
    #[default]
    No,
    /// Closer than in the last scan, but it is too early to be sure.
    Maybe,
    Yes,
}

struct Walk {
    last: Spot,
    /// Time and distance of each sighting.
    seen: Vec<(f64, f64)>,
}

#[derive(Default)]
pub struct Walks(Vec<Walk>);

impl Walk {
    /// How badly `s` fits as the next sighting; None if it must be somebody else.
    fn misfit(&self, now: f64, s: &Spot) -> Option<f64> {
        let same = match (&self.last.name, &s.name) {
            (Some(a), Some(b)) if a != b => return None,
            (Some(_), Some(_)) => 1.0,
            _ => 0.0,
        };
        let (then, metres) = *self.seen.last()?;
        if (metres - s.metres).abs() > MAX_SPEED * (now - then) {
            return None;
        }
        let middle = |[x, y, w, h]: [f64; 4]| (x + w / 2.0, y + h / 2.0);
        let ((x0, y0), (x1, y1)) = (middle(self.last.bbox), middle(s.bbox));
        Some((x0 - x1).hypot(y0 - y1) + (metres / s.metres).ln().abs() - same)
    }

    fn approach(&self) -> Approach {
        let closer = |a: f64, b: f64| b <= a * (1.0 - NOISE);
        let step = |w: &[(f64, f64)]| (w[0].1, w[1].1);
        let steps = || self.seen.windows(2).rev().map(step);
        // Still coming in the last scan?
        let Some((_, metres)) = steps().next().filter(|&(a, b)| closer(a, b)) else { return Approach::No };
        // Back to where the person last stood still or went away.
        let (mut from, mut n) = (metres, 0);
        for (a, b) in steps().take_while(|&(a, b)| !closer(b, a)) {
            from = a.max(from);
            n += closer(a, b) as u32;
        }
        if from < COMING_FROM {
            Approach::No
        } else if n >= 2 && from - metres >= COMING_DROP.max(0.15 * from) {
            Approach::Yes
        } else {
            Approach::Maybe
        }
    }
}

impl Walks {
    /// Adds the faces of one scan. Says for each whether that person is coming closer, and the last name
    /// they were recognised by.
    pub fn update(&mut self, now: f64, spots: Vec<Spot>) -> Vec<(Approach, Option<String>)> {
        self.0.retain(|p| p.seen.last().is_some_and(|(t, _)| now - t <= LOST));
        let mut pairs = vec![];
        for (i, s) in spots.iter().enumerate() {
            pairs.extend(self.0.iter().enumerate().filter_map(|(j, p)| Some((p.misfit(now, s)?, i, j))));
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mut walk_of, mut taken) = (vec![None; spots.len()], vec![false; self.0.len()]);
        for (_, i, j) in pairs {
            if walk_of[i].is_none() && !taken[j] {
                (walk_of[i], taken[j]) = (Some(j), true);
            }
        }
        let mut out = vec![];
        for (mut s, j) in spots.into_iter().zip(walk_of) {
            let Some(j) = j else {
                out.push((Approach::No, s.name.clone()));
                self.0.push(Walk { seen: vec![(now, s.metres)], last: s });
                continue;
            };
            let p = &mut self.0[j];
            s.name = s.name.or(p.last.name.take()); // one scan without recognising does not lose the name
            p.seen.retain(|(t, _)| now - t <= WINDOW);
            p.seen.push((now, s.metres));
            p.last = s;
            out.push((p.approach(), p.last.name.clone()));
        }
        out
    }

    /// People whose face was there a moment ago but was not found in the scan at `now`. Those for whom
    /// `hidden` is true are still there and only cover it.
    pub fn hidden(&mut self, now: f64, mut hidden: impl FnMut(&Spot) -> bool) -> Vec<Spot> {
        let mut out = vec![];
        for w in &mut self.0 {
            if w.seen.last().is_some_and(|(t, _)| *t < now) && hidden(&w.last) {
                w.seen.push((now, w.last.metres));
                out.push(w.last.clone());
            }
        }
        out
    }
}
