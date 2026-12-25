//! Reads hand signs near a face: waving, the OK sign and hands on the face.
//!
//! MediaPipe's palm model looks for hands around the face, its hand model marks 21 points on each,
//! and simple rules turn those points into a sign.
use crate::img::{Border, Img, apply, invert, rotation_matrix, warp};
use crate::models::{ZOO, iou, load};
use crate::vision::Pose;
use anyhow::Result;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::TensorRef;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sign {
    Waving,
    Ok,
    Chin,
    Mouth,
    Face,
    Lips,
}

impl Sign {
    #[cfg(test)]
    pub const ALL: [Sign; 6] = [Sign::Waving, Sign::Ok, Sign::Chin, Sign::Mouth, Sign::Face, Sign::Lips];

    pub fn sound(self) -> &'static str {
        match self {
            Sign::Waving => "sign_waving",
            Sign::Ok => "sign_ok",
            Sign::Chin => "sign_chin",
            Sign::Mouth => "sign_mouth",
            Sign::Face => "sign_face",
            Sign::Lips => "sign_lips",
        }
    }

    pub fn turkish(self) -> &'static str {
        match self {
            Sign::Waving => "el sallıyor",
            Sign::Ok => "tamam diyor",
            Sign::Chin => "düşünüyor",
            Sign::Mouth => "ağzını kapatıyor",
            Sign::Face => "yüzünü kapatıyor",
            Sign::Lips => "sus diyor",
        }
    }

    /// Too much of the face is covered to read a mood.
    pub fn hides_mood(self) -> bool {
        matches!(self, Sign::Mouth | Sign::Face)
    }
}

type Point = [f64; 2];
/// MediaPipe's 21 points: wrist, then four from the base to the tip of the thumb, index, middle, ring
/// and little finger. Measured from the mouth of an upright face; its eyes are at y = -1.
pub type Hand = [Point; 21];

const EYES: [Point; 2] = [[-0.45, -1.0], [0.45, -1.0]];
const NOSE: Point = [0.0, -0.4];
const MOUTH: Point = [0.0, 0.0];
const CHIN: Point = [0.0, 0.6];

fn dist(a: Point, b: Point) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Degrees between the direction from `a` to `b` and straight up.
fn lean(a: Point, b: Point) -> f64 {
    (b[0] - a[0]).atan2(a[1] - b[1]).to_degrees().abs()
}

/// Distance from `p` to the edge of the area around `points`; negative outside.
pub fn inside(p: Point, points: impl Iterator<Item = Point>) -> f64 {
    let mut points: Vec<Point> = points.collect();
    points.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let cross = |o: Point, a: Point, b: Point| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    // Convex hull: the lower and the upper chain, each from one end to the other.
    let chain = |points: &mut dyn Iterator<Item = &Point>| {
        let mut out: Vec<Point> = vec![];
        for &q in points {
            while out.len() >= 2 && cross(out[out.len() - 2], out[out.len() - 1], q) <= 0.0 {
                out.pop();
            }
            out.push(q);
        }
        out.pop();
        out
    };
    let mut hull = chain(&mut points.iter());
    hull.extend(chain(&mut points.iter().rev()));
    let (mut near, mut within) = (f64::MAX, true);
    for (i, &a) in hull.iter().enumerate() {
        let b = hull[(i + 1) % hull.len()];
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy).max(1e-12)).clamp(0.0, 1.0);
        near = near.min(dist(p, [a[0] + t * dx, a[1] + t * dy]));
        within &= cross(a, b, p) >= 0.0;
    }
    if within { near } else { -near }
}

struct Shape<'a> {
    hand: &'a Hand,
    /// How far each finger reaches from the wrist, compared with its middle joint: straight ones reach
    /// about 1.3, bent ones less than 1. Index, middle, ring, little finger.
    reach: [f64; 4],
    /// Length of the palm.
    palm: f64,
    center: Point,
}

impl<'a> Shape<'a> {
    fn new(hand: &'a Hand) -> Self {
        let reach = [8, 12, 16, 20].map(|tip| dist(hand[tip], hand[0]) / dist(hand[tip - 2], hand[0]).max(1e-6));
        let center = [0, 1].map(|i| hand.iter().map(|p| p[i]).sum::<f64>() / 21.0);
        Shape { hand, reach, palm: dist(hand[9], hand[0]), center }
    }

    fn straight(&self) -> [bool; 4] {
        self.reach.map(|r| r > 1.1)
    }

    /// Number of straight fingers, the thumb not counted.
    fn open(&self) -> usize {
        self.straight().iter().filter(|s| **s).count()
    }

    /// Average reach of the middle, ring and little finger.
    fn others(&self) -> f64 {
        self.reach[1..].iter().sum::<f64>() / 3.0
    }

    fn covers(&self, p: Point) -> f64 {
        inside(p, self.hand.iter().copied())
    }

    /// Distance between the tips of the thumb and the index finger, in palm lengths.
    fn pinch(&self) -> f64 {
        dist(self.hand[4], self.hand[8]) / self.palm
    }

    fn is_ok(&self) -> bool {
        let tips = [12, 16, 20].map(|i| self.hand[i][1]).iter().sum::<f64>() / 3.0;
        self.pinch() < 0.38
            && self.straight()[1..].iter().filter(|s| **s).count() >= 2
            && self.reach[0] < 1.22_f64.min(self.others() - 0.1)
            && lean(self.hand[0], self.hand[9]) < 75.0
            && tips < self.hand[8][1] // the other fingers stand above the circle; around a cup they are below
    }

    fn is_finger_on_lips(&self) -> bool {
        let [x, y] = self.hand[8];
        self.straight()[0]
            && self.reach[0] - self.others() > 0.12
            && x.abs() < 0.42
            && (-1.1..0.35).contains(&y)
            && lean(self.hand[5], self.hand[8]) < 30.0
    }

    fn is_waving(&self) -> bool {
        let [x, y] = self.center;
        let width = dist(self.hand[5], self.hand[17]) / self.palm;
        self.open() == 4
            && lean(self.hand[0], self.hand[9]) < 50.0
            && (0.42..0.85).contains(&width) // the palm faces the camera
            && self.pinch() > 0.5 // and holds nothing
            && self.palm > 0.95
            && (x.abs() > 1.3 || y < -2.0) // next to or above the face
            && y < 1.7
            && self.covers(MOUTH) < -0.8
    }

    fn is_on_chin(&self) -> bool {
        self.others() < 1.02 && self.center[0].abs() < 1.0 && self.center[1] > 0.4 && self.covers(CHIN) > -0.35
    }
}

/// The sign that these hands of one person make. The limits were set on about 380 photos and then checked
/// on 83 others: see the README.
pub fn read(hands: &[Hand]) -> Option<Sign> {
    let small: Vec<Shape> = hands.iter().map(Shape::new).filter(|s| (0.45..2.6).contains(&s.palm)).collect();
    let shapes = || small.iter().filter(|s| s.palm > 0.6);
    if shapes().any(Shape::is_ok) {
        return Some(Sign::Ok);
    }
    if shapes().any(Shape::is_finger_on_lips) {
        return Some(Sign::Lips);
    }
    // Two hands cover a face together. Bent fingers hold something, for example a cup.
    let near: Vec<_> = shapes().filter(|s| s.center[0].abs() < 2.0 && s.open() >= 2).collect();
    if !near.is_empty() {
        let covers = |p| inside(p, near.iter().flat_map(|s| s.hand.iter().copied()));
        let [a, b] = EYES.map(covers);
        if a.max(b) > -0.1 && (covers(NOSE) > -0.25 || a.min(b) > -0.4) {
            return Some(Sign::Face);
        }
        if covers(MOUTH) > -0.12 {
            return Some(Sign::Mouth);
        }
    }
    if shapes().any(Shape::is_waving) {
        return Some(Sign::Waving);
    }
    // A hand under the chin is often seen from its narrow side.
    small.iter().any(Shape::is_on_chin).then_some(Sign::Chin)
}

/// Side of the square that is searched for hands, in face sizes.
const REACH: f64 = 4.5;
const PALM_SIDE: usize = 192;
const HAND_SIDE: usize = 224;
const PALM_SCORE: f32 = 0.5;
const HAND_SCORE: f32 = 0.7;
/// Hands looked at per person; more belong to somebody else.
const MAX_HANDS: usize = 3;

/// A square of `src` around `center`, `side` wide and turned by `angle`, scaled to `out` pixels; and the
/// matrix from its pixels back to `src`.
fn cut(src: &Img, center: Point, side: f64, angle: f64, out: usize) -> (Img, [f64; 6]) {
    let k = side / out as f64;
    let mut back = invert(rotation_matrix(0.0, 0.0, angle)).map(|v| v * k);
    let half = out as f64 / 2.0;
    let (x, y) = apply(back, half, half);
    (back[2], back[5]) = (center[0] - x, center[1] - y);
    (warp(src, back, out, out, Border::Zero), back)
}

/// Like `cut`, but averages pixels first when much is scaled down.
fn cut_small(src: &Img, center: Point, side: f64, angle: f64, out: usize) -> (Img, [f64; 6]) {
    if side < 2.0 * out as f64 || src.w < 4 || src.h < 4 {
        return cut(src, center, side, angle, out);
    }
    let half = src.resize(src.w / 2, src.h / 2);
    let (img, back) = cut_small(&half, center.map(|v| v / 2.0), side / 2.0, angle, out);
    (img, back.map(|v| v * 2.0))
}

struct Palm {
    score: f32,
    /// x, y, w, h.
    bbox: [f64; 4],
    /// Wrist, bases of the index, middle, ring and little finger, two points on the thumb.
    points: [Point; 7],
}

/// The palm model answers for 2016 fixed places: two for each cell of a 24 x 24 grid, six for 12 x 12.
fn decode_palms(places: &[f32], scores: &[f32]) -> Vec<Palm> {
    let mut palms = vec![];
    for (i, logit) in scores.iter().enumerate() {
        let score = 1.0 / (1.0 + (-logit).exp());
        if score < PALM_SCORE {
            continue;
        }
        let (cell, n) = if i < 1152 { (i / 2, 24) } else { ((i - 1152) / 6, 12) };
        let at = [cell % n, cell / n].map(|c| (c as f64 + 0.5) / n as f64 * PALM_SIDE as f64);
        let v: [f64; 18] = std::array::from_fn(|k| places[i * 18 + k] as f64);
        palms.push(Palm {
            score,
            bbox: [at[0] + v[0] - v[2] / 2.0, at[1] + v[1] - v[3] / 2.0, v[2], v[3]],
            points: std::array::from_fn(|p| [at[0] + v[4 + 2 * p], at[1] + v[5 + 2 * p]]),
        });
    }
    palms.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Palm> = vec![];
    for p in palms {
        if kept.iter().all(|k| iou(k.bbox, p.bbox) <= 0.3) {
            kept.push(p);
        }
    }
    kept
}

pub struct HandReader {
    palm: Session,
    hand: Session,
    turn: Turn,
}

/// Which scans look for hands: all of them once there was a hand, otherwise every second one. That saves
/// a tenth of the processor time while people just stand there.
#[derive(Default)]
pub struct Turn {
    pub found: bool,
    rested: bool,
}

impl Turn {
    /// Call once per scan.
    pub fn next(&mut self) -> bool {
        self.rested = !self.rested && !std::mem::take(&mut self.found);
        !self.rested
    }
}

fn input(img: &Img) -> Vec<f32> {
    img.data.iter().map(|v| *v as f32 / 255.0).collect()
}

impl HandReader {
    pub fn load(env: &Environment, base: &Path, threads: usize) -> Result<Self> {
        let model = |name: &str| {
            let file = format!("{name}_mediapipe_2023feb.onnx");
            load(env, &base.join(&file), &format!("{ZOO}/{name}_mediapipe/{file}"), threads, |m| Ok(m.to_vec()))
        };
        Ok(HandReader {
            palm: model("palm_detection")?,
            hand: model("handpose_estimation")?,
            turn: Turn { found: true, rested: false },
        })
    }

    /// Whether this scan should look for hands.
    pub fn due(&mut self) -> bool {
        self.turn.next()
    }

    /// The sign that the person with this face makes. Hands closer to one of the `others` are theirs.
    pub fn sign(&mut self, frame: &Img, face: &Pose, others: &[Pose]) -> Result<Option<Sign>> {
        Ok(read(&self.find(frame, face, others)?))
    }

    fn find(&mut self, frame: &Img, face: &Pose, others: &[Pose]) -> Result<Vec<Hand>> {
        let size = face.w.max(face.h);
        let upright = rotation_matrix(0.0, 0.0, face.angle);
        // People hold their hands lower rather than higher than the face.
        let (dx, dy) = apply(invert(upright), 0.0, 0.3 * size);
        let (view, back) = cut_small(frame, [face.cx + dx, face.cy + dy], REACH * size, face.angle, PALM_SIDE);
        let pixels = input(&view);
        let shape = [1, PALM_SIDE, PALM_SIDE, 3];
        let out = self.palm.run(ort::inputs!["input_1" => TensorRef::from_array_view((shape, &*pixels))?])?;
        let palms = decode_palms(
            out["Identity"].try_extract_tensor::<f32>()?.1,
            out["Identity_1"].try_extract_tensor::<f32>()?.1,
        );
        drop(out);

        // From the picture to the face's own units.
        let mid = |a: Point, b: Point| [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
        let [right_eye, left_eye, _, right_mouth, left_mouth] = face.marks;
        let (eyes, mouth) = (mid(right_eye, left_eye), mid(right_mouth, left_mouth));
        let unit = dist(eyes, mouth).max(1.0);
        let down = [(mouth[0] - eyes[0]) / unit, (mouth[1] - eyes[1]) / unit];
        let relative = |p: Point| {
            let (x, y) = ((p[0] - mouth[0]) / unit, (p[1] - mouth[1]) / unit);
            [x * down[1] - y * down[0], x * down[0] + y * down[1]]
        };

        let mut hands = vec![];
        for palm in palms {
            let points = palm.points.map(|p| <[f64; 2]>::from(apply(back, p[0], p[1])));
            let away = |f: &Pose| dist(points[0], [f.cx, f.cy]) / f.w.max(f.h).max(1.0);
            if hands.len() < MAX_HANDS
                && others.iter().all(|o| away(o) >= away(face))
                && let Some(hand) = self.points(frame, &points)?
            {
                hands.push(hand.map(relative));
            }
        }
        self.turn.found |= !hands.is_empty();
        Ok(hands)
    }

    /// The 21 points of the hand with this palm, in pixels of `frame`.
    fn points(&mut self, frame: &Img, palm: &[Point; 7]) -> Result<Option<Hand>> {
        // Turn the hand so that the fingers point up and cut it out like MediaPipe does.
        let (wrist, middle) = (palm[0], palm[2]);
        let angle = (middle[1] - wrist[1]).atan2(middle[0] - wrist[0]).to_degrees() + 90.0;
        let turn = rotation_matrix(0.0, 0.0, angle);
        let turned = palm.map(|p| apply(turn, p[0], p[1]));
        let (mut lo, mut hi) = ((f64::MAX, f64::MAX), (f64::MIN, f64::MIN));
        for (x, y) in turned {
            (lo, hi) = ((lo.0.min(x), lo.1.min(y)), (hi.0.max(x), hi.1.max(y)));
        }
        let (w, h) = (hi.0 - lo.0, hi.1 - lo.1);
        let center = apply(invert(turn), (lo.0 + hi.0) / 2.0, (lo.1 + hi.1) / 2.0 - 0.4 * h);
        let (view, back) = cut_small(frame, center.into(), 3.0 * w.max(h), angle, HAND_SIDE);
        let pixels = input(&view);
        let shape = [1, HAND_SIDE, HAND_SIDE, 3];
        let out = self.hand.run(ort::inputs!["input_1" => TensorRef::from_array_view((shape, &*pixels))?])?;
        if out["Identity_1"].try_extract_tensor::<f32>()?.1[0] < HAND_SCORE {
            return Ok(None);
        }
        let v = out["Identity"].try_extract_tensor::<f32>()?.1;
        Ok(Some(std::array::from_fn(|i| apply(back, v[i * 3] as f64, v[i * 3 + 1] as f64).into())))
    }
}
