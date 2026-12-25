//! Finds faces at any camera rotation and turns each one upright.
//!
//! YuNet only knows upright faces. Past about 25 degrees it misses them or, worse, reports an
//! upright-looking face on an upside-down head, so its landmarks cannot reveal the rotation. Its
//! score can: it is highest when the face really is upright. Angles are degrees counter-clockwise
//! that a picture must be turned to make a face upright, usually in steps of 45.
use crate::config::{DETECT_W, FACE_PAD, SCORE_THR, THREADS};
use crate::img::{Border, Img, apply, invert, rotation_matrix, warp, warp_within};
use crate::models::{Detector, Face, iou};
use anyhow::Result;
use ort::environment::Environment;
use std::path::{Path, PathBuf};

const STEP: i32 = 45;
/// Good enough to compare angles, not to believe that there is a face.
const LOW_SCORE: f32 = 0.3;

/// A picture turned by some angle, with the matrix that maps its pixels back to the original.
pub struct View {
    pub img: Img,
    pub back: [f64; 6],
}

impl View {
    /// Shows all of `src`, scaled down if needed to at most `max_area` pixels.
    pub fn new(src: &Img, angle: i32, max_area: usize) -> View {
        let (sin, cos) = (angle as f64).to_radians().sin_cos();
        let (w, h) = (src.w as f64, src.h as f64);
        let (tw, th) = (w * cos.abs() + h * sin.abs(), w * sin.abs() + h * cos.abs());
        let k = (max_area as f64 / (tw * th)).sqrt().min(1.0);
        if angle.rem_euclid(360) == 0 && k > 0.99 {
            return View { img: src.clone(), back: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0] };
        }
        let center = ((w - 1.0) / 2.0, (h - 1.0) / 2.0);
        Self::cut(src, center, angle, k, (tw * k).round() as usize, (th * k).round() as usize)
    }

    /// `w` x `h` pixels around `center` (x, y in `src`), turned by `angle` and scaled by `k`.
    fn cut(src: &Img, center: (f64, f64), angle: i32, k: f64, w: usize, h: usize) -> View {
        let mut m = rotation_matrix(0.0, 0.0, angle as f64).map(|v| v * k);
        let (x, y) = apply(m, center.0, center.1);
        (m[2], m[5]) = ((w as f64 - 1.0) / 2.0 - x, (h as f64 - 1.0) / 2.0 - y);
        let back = invert(m);
        View { img: warp(src, back, w, h, Border::Zero), back }
    }
}

/// Where a face is and how it is turned. `w` and `h` are measured along the face, not the picture.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pose {
    pub cx: f64,
    pub cy: f64,
    pub w: f64,
    pub h: f64,
    pub angle: f64,
    /// Right eye, left eye, nose, right and left mouth corner.
    pub marks: [[f64; 2]; 5],
}

impl Pose {
    fn new(face: &Face, back: [f64; 6]) -> Pose {
        let [x, y, w, h] = face.bbox.map(f64::from);
        let (cx, cy) = apply(back, x + w / 2.0, y + h / 2.0);
        let marks = face.marks.map(|[x, y]| <[f64; 2]>::from(apply(back, x as f64, y as f64)));
        let [right, left, ..] = marks;
        let k = back[0].hypot(back[3]);
        let angle = (left[1] - right[1]).atan2(left[0] - right[0]).to_degrees();
        Pose { cx, cy, w: w * k, h: h * k, angle, marks }
    }

    fn scaled(self, k: f64) -> Pose {
        let marks = self.marks.map(|p| p.map(|v| v * k));
        Pose { cx: self.cx * k, cy: self.cy * k, w: self.w * k, h: self.h * k, marks, ..self }
    }

    /// Box around the face as x, y, w, h fractions of a `width` x `height` picture.
    pub fn bounds(&self, width: usize, height: usize) -> [f64; 4] {
        let sideways = (45.0..135.0).contains(&self.angle.abs());
        let (w, h) = if sideways { (self.h, self.w) } else { (self.w, self.h) };
        let (pw, ph) = (width as f64, height as f64);
        [(self.cx - w / 2.0) / pw, (self.cy - h / 2.0) / ph, w / pw, h / ph]
    }
}

/// Cuts one face out of `frame` and levels it, with `FACE_PAD` around it.
pub fn crop_face(frame: &Img, p: &Pose) -> Option<Img> {
    cut_level(frame, p, p.w * (1.0 + 2.0 * FACE_PAD), p.h * (1.0 + 2.0 * FACE_PAD))
}

/// The levelled face in a tight square, for the emotion model: it reads moods worse from faces that
/// are squashed to a square or have much around them.
pub fn crop_square(frame: &Img, p: &Pose) -> Option<Img> {
    let side = p.w.max(p.h);
    cut_level(frame, p, side, side)
}

/// `cw` x `ch` pixels around the face, as far as they are inside the picture.
fn cut_level(frame: &Img, p: &Pose, cw: f64, ch: f64) -> Option<Img> {
    // Work inside a square around the face; its edge pixels are repeated outwards.
    let half = (cw.hypot(ch).ceil() as i64 + 4) / 2;
    let span = |c: f64, max: usize| {
        let c = c as i64;
        ((c - half).clamp(0, max as i64) as usize, (c + half).clamp(0, max as i64) as usize)
    };
    let ((rx0, rx1), (ry0, ry1)) = (span(p.cx, frame.w), span(p.cy, frame.h));
    let from = |c: f64, size: f64, lo: usize| ((c - size / 2.0) as i64).max(lo as i64);
    let to = |c: f64, size: f64, hi: usize| ((c + size / 2.0) as i64).min(hi as i64);
    let (x0, y0) = (from(p.cx, cw, rx0), from(p.cy, ch, ry0));
    let (w, h) = (to(p.cx, cw, rx1) - x0, to(p.cy, ch, ry1) - y0);
    if w < 20 || h < 20 {
        return None;
    }
    let mut inv = invert(rotation_matrix(p.cx, p.cy, p.angle));
    (inv[2], inv[5]) = apply(inv, x0 as f64, y0 as f64);
    Some(warp_within(frame, [rx0, ry0, rx1, ry1], inv, w as usize, h as usize, Border::Replicate))
}

/// Faces in `small`, looked at from `angle`. Their rotation is only right if `angle` is.
pub fn poses(det: &mut Detector, small: &Img, angle: i32, max_area: usize) -> Result<Vec<Pose>> {
    let view = View::new(small, angle, max_area);
    Ok(det.detect(&view.img, SCORE_THR)?.iter().map(|f| Pose::new(f, view.back)).collect())
}

/// Compares the scores of one face at every angle. Returns the best angle and the pose seen there.
fn best_pose(det: &mut Detector, small: &Img, p: &Pose) -> Result<Option<(i32, Pose)>> {
    const SIDE: usize = 160;
    let k = SIDE as f64 / (p.w.max(p.h) * 1.8);
    let mut best = (SCORE_THR, None);
    let mut scores = [0.0f32; (360 / STEP) as usize];
    for (i, score) in scores.iter_mut().enumerate() {
        let angle = i as i32 * STEP;
        let view = View::cut(small, (p.cx, p.cy), angle, k, SIDE, SIDE);
        for f in det.detect(&view.img, LOW_SCORE)? {
            // Ignore a neighbour's face at the edge.
            let [x, y, w, h] = f.bbox.map(f64::from);
            let off = (x + w / 2.0 - SIDE as f64 / 2.0).hypot(y + h / 2.0 - SIDE as f64 / 2.0);
            if off >= SIDE as f64 * 0.3 {
                continue;
            }
            *score = score.max(f.score);
            if f.score > best.0 {
                best = (f.score, Some((angle, Pose::new(&f, view.back))));
            }
        }
    }
    Ok(best.1.map(|(angle, pose)| (angle, Pose { angle: tilt(&scores, (angle / STEP) as usize), ..pose })))
}

/// The face's rotation from its scores at every angle, `best` being the index of the highest. YuNet's
/// landmarks look upright even on a head tilted by 20 degrees, but the scores on both sides differ:
/// this is the top of the parabola through them.
pub fn tilt(scores: &[f32], best: usize) -> f64 {
    let n = scores.len();
    let at = |i: usize| scores[i % n] as f64;
    let (left, top, right) = (at(best + n - 1), at(best), at(best + 1));
    let bend = 2.0 * top - left - right;
    let shift = if bend > 1e-6 { ((right - left) / (2.0 * bend)).clamp(-0.5, 0.5) } else { 0.0 };
    // Small differences are noise; the face is then as straight as it looks.
    let shift = if shift.abs() < 0.25 { 0.0 } else { shift };
    let angle = (best as f64 + shift) * STEP as f64;
    if angle > 180.0 { angle - 360.0 } else { angle }
}

/// YuNet is unreliable on very large faces: at full size it lost 14 of 30 close-up test faces, at 320 none.
const RECHECK_SIDE: usize = 320;

pub struct Found {
    /// Upright face in a square, for the emotion model.
    pub crop: Img,
    /// Upright face with some space around it, at most RECHECK_SIDE large, and the face detected again
    /// in it, for recognition.
    pub small: Img,
    pub face: Face,
    pub bbox: [f64; 4],
    /// Face width and area in DETECT_W pixels.
    pub width: f64,
    pub area: f64,
    /// In pixels of the frame.
    pub pose: Pose,
}

/// Finds faces and remembers how the camera is turned between scans.
pub struct Finder {
    det: Detector,
    /// Looks while nobody is in view: one thread takes a little longer but costs a quarter less CPU,
    /// because two threads mostly wait for each other and for memory.
    idle: Detector,
    alone: bool,
    pub angle: i32,
    tried: usize,
    scans: usize,
    /// Where someone tilted differently from the others was seen in the last scan.
    second: Option<i32>,
}

impl Finder {
    pub fn load(env: &Environment, base: &Path) -> Result<Self> {
        let (det, idle) = (Detector::load(env, base, THREADS)?, Detector::load(env, base, 1)?);
        Ok(Finder { det, idle, alone: true, angle: 0, tried: 0, scans: 0, second: None })
    }

    /// Forgets how the camera was turned.
    pub fn reset(&mut self) {
        (self.alone, self.angle, self.tried, self.scans, self.second) = (true, 0, 0, 0, None);
    }

    /// Looks from the remembered angle. If nobody is there, also tries one other angle, so a newly
    /// turned camera is noticed within `SEARCH.len()` scans. If somebody is there, now and then also
    /// looks for others whose heads are tilted too far to be found from that angle.
    pub fn find(&mut self, frame: &Img) -> Result<Vec<Found>> {
        let small = shrink_for_detection(frame);
        let area = small.w.next_multiple_of(32) * small.h.next_multiple_of(32);
        let mut found = self.look(frame, &small, self.angle, area, &[])?;
        if found.is_empty() {
            let other = self.angle + SEARCH[self.tried % SEARCH.len()];
            self.tried += 1;
            found = self.look(frame, &small, other, area / 2, &[])?;
        } else {
            self.scans += 1;
            let turn = if self.scans % (2 * SECOND_LOOK) == 0 { STEP } else { -STEP };
            let due = self.scans % SECOND_LOOK == 0;
            if let Some(other) = self.second.or(due.then_some(self.angle + turn)) {
                let more = self.look(frame, &small, other, area / 2, &found)?;
                self.second = (!more.is_empty()).then_some(other);
                found.extend(more);
            }
        }
        if let Some(largest) = found.iter().max_by(|a, b| a.area.total_cmp(&b.area)) {
            let turned = next_angle(self.angle, largest.pose.angle);
            if turned != self.angle && found.len() > 1 {
                self.second = Some(self.angle); // the others may still be seen best from there
            }
            (self.angle, self.tried) = (turned, 0);
        }
        self.alone = found.is_empty();
        Ok(found)
    }

    /// Faces seen from `angle` that are not among the `known` ones.
    fn look(
        &mut self,
        frame: &Img,
        small: &Img,
        angle: i32,
        max_area: usize,
        known: &[Found],
    ) -> Result<Vec<Found>> {
        let mut out = vec![];
        let det = if self.alone { &mut self.idle } else { &mut self.det };
        for seen in poses(det, small, angle, max_area)? {
            let bbox = seen.bounds(small.w, small.h);
            if known.iter().any(|k| iou(k.bbox, bbox) > 0.2) {
                continue;
            }
            let Some((best, pose)) = best_pose(&mut self.det, small, &seen)? else { continue };
            // The first look is sharper, so keep it when its angle was right.
            let pose = if best == angle.rem_euclid(360) { Pose { angle: pose.angle, ..seen } } else { pose };
            let in_frame = pose.scaled(frame.w as f64 / small.w as f64);
            let (Some(crop), Some(mood)) = (crop_face(frame, &in_frame), crop_square(frame, &in_frame)) else {
                continue;
            };
            let recheck = shrink(&crop, RECHECK_SIDE);
            let again = self.det.detect(&recheck, SCORE_THR)?;
            let Some(face) = again.into_iter().next() else { continue }; // sorted by score
            out.push(Found {
                crop: mood,
                small: recheck,
                face,
                bbox: pose.bounds(small.w, small.h),
                width: pose.w,
                area: pose.w * pose.h,
                pose: in_frame,
            });
        }
        Ok(out)
    }
}

/// The camera angle to remember after seeing the largest face at `face` degrees. One person tilting
/// their head must not turn the view, or the upright people next to them are no longer found.
pub fn next_angle(camera: i32, face: f64) -> i32 {
    const HEAD_TILT: f64 = 35.0;
    let off = (face - camera as f64 + 180.0).rem_euclid(360.0) - 180.0;
    if off.abs() <= HEAD_TILT { camera } else { step(face) }
}

/// The nearest multiple of STEP, 0..360.
fn step(angle: f64) -> i32 {
    ((angle / STEP as f64).round() as i32 * STEP).rem_euclid(360)
}

/// Every this many scans, one goes on to look from a second angle.
const SECOND_LOOK: usize = 4;

/// Order in which other angles are tried, relative to the last known one: quarter turns first.
pub const SEARCH: [i32; 7] = [90, 270, 180, 45, 315, 135, 225];

pub fn shrink(img: &Img, max_side: usize) -> Img {
    let s = (max_side as f64 / img.w.max(img.h) as f64).min(1.0);
    let dim = |v: usize| ((v as f64 * s) as usize).max(1);
    img.resize(dim(img.w), dim(img.h))
}

pub fn shrink_for_detection(frame: &Img) -> Img {
    if frame.w <= DETECT_W { frame.clone() } else { frame.resize(DETECT_W, frame.h * DETECT_W / frame.w) }
}

/// The angle, in multiples of `step`, that makes the clearest face upright; None without a face.
pub fn best_angle(det: &mut Detector, small: &Img, threshold: f32, step: i32) -> Result<Option<i32>> {
    let mut best = None;
    let mut score = threshold;
    for angle in (0..360).step_by(step as usize) {
        let view = View::new(small, angle, small.w * small.h);
        for f in det.detect(&view.img, score)? {
            if f.score > score {
                (score, best) = (f.score, Some((angle, Pose::new(&f, view.back))));
            }
        }
    }
    let Some((angle, seen)) = best else { return Ok(None) };
    // Whole pictures of close faces score alike at every angle; the face alone tells them apart.
    Ok(Some(match best_pose(det, small, &seen)? {
        Some((_, pose)) => ((pose.angle / step as f64).round() as i32 * step).rem_euclid(360),
        None => angle,
    }))
}

/// Shrinks a photo to 640 px and turns it until its faces are upright.
pub fn auto_rotate(det: &mut Detector, photo: &Img, threshold: f32) -> Result<(Img, Vec<Face>)> {
    let small = shrink(photo, 640);
    let Some(angle) = best_angle(det, &small, threshold, STEP)? else { return Ok((small, vec![])) };
    let img = View::new(&small, angle, small.w * small.h).img;
    let faces = det.detect(&img, threshold)?;
    Ok((img, faces))
}

/// Sorted .jpg files in a folder; empty when it does not exist.
pub fn photos(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "jpg"))
        .collect();
    v.sort();
    v
}
