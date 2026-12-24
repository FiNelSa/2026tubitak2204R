//! Finds faces and turns each one upright.
use crate::config::{DETECT_W, FACE_PAD, SCORE_THR};
use crate::img::{Border, Img, apply, invert, rotation_matrix, warp_within};
use crate::models::{Detector, Face};
use anyhow::Result;
use std::path::{Path, PathBuf};

pub fn is_upright(m: &[[f32; 2]; 5]) -> bool {
    m[0][1] + m[1][1] < m[3][1] + m[4][1]
}

/// Cuts one face out of `frame` with its eye line horizontal. `face` is in detection pixels = frame pixels * `scale`.
pub fn crop_upright(frame: &Img, face: &Face, scale: f32) -> Option<Img> {
    let [x, y, bw, bh] = face.bbox.map(|v| (v / scale) as f64);
    let marks = face.marks.map(|p| p.map(|v| (v / scale) as f64));
    let (px, py) = (bw * FACE_PAD, bh * FACE_PAD);
    let angle = (marks[1][1] - marks[0][1]).atan2(marks[1][0] - marks[0][0]).to_degrees();
    let (cx, cy) = (x + bw * 0.5, y + bh * 0.5);
    let sideways = angle.abs() > 45.0 && angle.abs() < 135.0;
    let (cw, ch) = if sideways { (bh + 2.0 * py, bw + 2.0 * px) } else { (bw + 2.0 * px, bh + 2.0 * py) };

    // Work inside a square around the face; its edge pixels are repeated outwards.
    let half = (cw.hypot(ch).ceil() as i64 + 4) / 2;
    let span = |c: f64, max: usize| {
        let c = c as i64;
        ((c - half).clamp(0, max as i64) as usize, (c + half).clamp(0, max as i64) as usize)
    };
    let ((rx0, rx1), (ry0, ry1)) = (span(cx, frame.w), span(cy, frame.h));
    let from = |c: f64, size: f64, lo: usize| ((c - size / 2.0) as i64).max(lo as i64);
    let to = |c: f64, size: f64, hi: usize| ((c + size / 2.0) as i64).min(hi as i64);
    let (x0, y0) = (from(cx, cw, rx0), from(cy, ch, ry0));
    let (w, h) = (to(cx, cw, rx1) - x0, to(cy, ch, ry1) - y0);
    if w < 20 || h < 20 {
        return None;
    }

    let m = rotation_matrix(cx, cy, angle);
    let mut inv = invert(m);
    (inv[2], inv[5]) = apply(inv, x0 as f64, y0 as f64);
    let crop = warp_within(frame, [rx0, ry0, rx1, ry1], inv, w as usize, h as usize, Border::Replicate);
    // Judged after the rotation; the Python version used the original positions and could flip twice.
    let turned = marks.map(|[x, y]| {
        let (x, y) = apply(m, x, y);
        [x as f32, y as f32]
    });
    Some(if is_upright(&turned) { crop } else { crop.rotate90(2) })
}

/// YuNet is unreliable on very large faces: at full size it lost 14 of 30 close-up test faces, at 320 none.
const RECHECK_SIDE: usize = 320;

pub struct Found {
    /// Upright face, for the emotion model.
    pub crop: Img,
    /// `crop` at RECHECK_SIDE, with the face detected again in it, for recognition.
    pub small: Img,
    pub face: Face,
    pub bbox: [f64; 4],
    /// Box width and area in DETECT_W pixels.
    pub width: f64,
    pub area: f64,
}

/// `small` is `frame` scaled down for detection.
pub fn find_faces(det: &mut Detector, frame: &Img, small: &Img) -> Result<Vec<Found>> {
    let scale = small.w as f32 / frame.w as f32;
    let mut out = vec![];
    for f in det.detect(small, SCORE_THR)? {
        let Some(crop) = crop_upright(frame, &f, scale) else { continue };
        let recheck = shrink(&crop, RECHECK_SIDE);
        let again = det.detect(&recheck, SCORE_THR)?;
        let Some(face) = again.into_iter().next() else { continue }; // sorted by score
        let [x, y, w, h] = f.bbox.map(f64::from);
        let (sw, sh) = (small.w as f64, small.h as f64);
        out.push(Found { crop, small: recheck, face, bbox: [x / sw, y / sh, w / sw, h / sh], width: w, area: w * h });
    }
    Ok(out)
}

pub fn shrink(img: &Img, max_side: usize) -> Img {
    let s = (max_side as f64 / img.w.max(img.h) as f64).min(1.0);
    let dim = |v: usize| ((v as f64 * s) as usize).max(1);
    img.resize(dim(img.w), dim(img.h))
}

pub fn shrink_for_detection(frame: &Img) -> Img {
    if frame.w <= DETECT_W { frame.clone() } else { frame.resize(DETECT_W, frame.h * DETECT_W / frame.w) }
}

fn upright_faces(det: &mut Detector, img: &Img, threshold: f32) -> Result<Vec<Face>> {
    Ok(det.detect(img, threshold)?.into_iter().filter(|f| is_upright(&f.marks)).collect())
}

/// Clockwise quarter turns that make the clearest face upright, or None when no face is found.
pub fn best_rotation(det: &mut Detector, small: &Img, threshold: f32) -> Result<Option<u8>> {
    let mut best = (None, 0.0);
    for turns in 0..4 {
        for f in upright_faces(det, &small.rotate90(turns), threshold)? {
            if f.score > best.1 {
                best = (Some(turns), f.score);
            }
        }
    }
    Ok(best.0)
}

/// Shrinks a photo to 640 px and, if needed, turns it until its faces are upright.
pub fn auto_rotate(det: &mut Detector, photo: &Img, threshold: f32) -> Result<(Img, Vec<Face>)> {
    let small = shrink(photo, 640);
    let faces = upright_faces(det, &small, threshold)?;
    if !faces.is_empty() {
        return Ok((small, faces));
    }
    match best_rotation(det, &small, threshold)? {
        Some(turns) if turns > 0 => {
            let turned = small.rotate90(turns);
            let faces = upright_faces(det, &turned, threshold)?;
            Ok((turned, faces))
        }
        _ => Ok((small, vec![])),
    }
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
