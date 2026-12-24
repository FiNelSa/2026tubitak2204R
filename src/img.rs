//! RGB images and the few OpenCV operations the project needs.
use anyhow::{Result, ensure};
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::{DecoderOptions, JpegScale};

#[derive(Clone, Copy, PartialEq)]
pub enum Border {
    Zero,
    Replicate,
}

#[derive(Clone)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

impl Img {
    pub fn new(w: usize, h: usize) -> Self {
        Img { w, h, data: vec![0; w * h * 3] }
    }

    pub fn decode(jpeg: &[u8], scale: Option<JpegScale>) -> Result<Img> {
        let opts = DecoderOptions::new_fast().jpeg_set_out_colorspace(ColorSpace::RGB).jpeg_set_scale(scale);
        let mut d = JpegDecoder::new_with_options(ZCursor::new(jpeg), opts);
        let data = d.decode()?;
        let info = d.info().ok_or_else(|| anyhow::anyhow!("bozuk JPEG"))?;
        let (mut w, mut h) = (info.width as usize, info.height as usize);
        if let Some(s) = scale {
            (w, h) = (w.div_ceil(ratio(s)), h.div_ceil(ratio(s)));
        }
        ensure!(data.len() == w * h * 3, "beklenmeyen JPEG boyutu");
        Ok(Img { w, h, data })
    }

    pub fn encode(&self, quality: u8) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(self.data.len() / 8);
        jpeg_encoder::Encoder::new(&mut out, quality).encode(
            &self.data,
            self.w as u16,
            self.h as u16,
            jpeg_encoder::ColorType::Rgb,
        )?;
        Ok(out)
    }

    /// Clockwise quarter turns.
    pub fn rotate90(&self, turns: u8) -> Img {
        let (w, h) = (self.w, self.h);
        let mut out = if turns % 2 == 1 { Img::new(h, w) } else { Img::new(w, h) };
        for y in 0..h {
            for x in 0..w {
                let (nx, ny) = match turns % 4 {
                    0 => (x, y),
                    1 => (h - 1 - y, x),
                    2 => (w - 1 - x, h - 1 - y),
                    _ => (y, w - 1 - x),
                };
                let (s, d) = ((y * w + x) * 3, (ny * out.w + nx) * 3);
                out.data[d..d + 3].copy_from_slice(&self.data[s..s + 3]);
            }
        }
        out
    }

    /// cv2.resize with INTER_LINEAR, including OpenCV's integer rounding: YuNet's boxes shift
    /// noticeably when pixels differ by even one level.
    pub fn resize(&self, w: usize, h: usize) -> Img {
        if (w, h) == (self.w, self.h) {
            return self.clone();
        }
        if (w * 2, h * 2) == (self.w, self.h) {
            return self.halve();
        }
        // Source pixel pair and the second one's weight, in 1/2048.
        let axis = |n: usize, src: usize| -> Vec<(usize, usize, i32)> {
            let scale = src as f64 / n as f64;
            (0..n)
                .map(|i| {
                    let p = ((i as f64 + 0.5) * scale - 0.5).clamp(0.0, (src - 1) as f64) as f32;
                    (p as usize, (p as usize + 1).min(src - 1), (p.fract() * 2048.0).round_ties_even() as i32)
                })
                .collect()
        };
        let (xs, ys) = (axis(w, self.w), axis(h, self.h));
        let mut out = Img::new(w, h);
        for (row, &(y0, y1, fy)) in out.data.chunks_exact_mut(w * 3).zip(&ys) {
            let a = &self.data[y0 * self.w * 3..][..self.w * 3];
            let b = &self.data[y1 * self.w * 3..][..self.w * 3];
            for (px, &(x0, x1, fx)) in row.chunks_exact_mut(3).zip(&xs) {
                for c in 0..3 {
                    let across = |r: &[u8]| (r[x0 * 3 + c] as i32 * (2048 - fx) + r[x1 * 3 + c] as i32 * fx) >> 4;
                    px[c] = ((((across(a) * (2048 - fy)) >> 16) + ((across(b) * fy) >> 16) + 2) >> 2) as u8;
                }
            }
        }
        out
    }

    fn halve(&self) -> Img {
        let mut out = Img::new(self.w / 2, self.h / 2);
        let mean = |a: u8, b: u8| (a as u16 + b as u16 + 1) >> 1;
        let rows = self.data.chunks_exact(self.w * 6);
        for (row, pair) in out.data.chunks_exact_mut(self.w / 2 * 3).zip(rows) {
            let (a, b) = pair.split_at(self.w * 3);
            for ((px, a), b) in row.chunks_exact_mut(3).zip(a.chunks_exact(6)).zip(b.chunks_exact(6)) {
                for c in 0..3 {
                    px[c] = ((mean(a[c], b[c]) + mean(a[c + 3], b[c + 3]) + 1) >> 1) as u8;
                }
            }
        }
        out
    }

    pub fn fill_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, color: [u8; 3]) {
        let clamp = |v: i32, max: usize| v.clamp(0, max as i32) as usize;
        let (x0, x1) = (clamp(x0, self.w), clamp(x1, self.w));
        for y in clamp(y0, self.h)..clamp(y1, self.h) {
            for px in self.data[(y * self.w + x0) * 3..(y * self.w + x1.max(x0)) * 3].chunks_exact_mut(3) {
                px.copy_from_slice(&color);
            }
        }
    }

    pub fn outline(&mut self, [x, y, w, h]: [i32; 4], t: i32, color: [u8; 3]) {
        self.fill_rect(x, y, x + w, y + t, color);
        self.fill_rect(x, y + h - t, x + w, y + h, color);
        self.fill_rect(x, y, x + t, y + h, color);
        self.fill_rect(x + w - t, y, x + w, y + h, color);
    }
}

/// Only the 1/2, 1/4 and 1/8 scales are used here.
fn ratio(s: JpegScale) -> usize {
    match s {
        JpegScale::Half => 2,
        JpegScale::Quarter => 4,
        _ => 8,
    }
}

/// cv2.getRotationMatrix2D with scale 1: [a, b, tx, c, d, ty].
pub fn rotation_matrix(cx: f64, cy: f64, degrees: f64) -> [f64; 6] {
    let (b, a) = degrees.to_radians().sin_cos();
    [a, b, (1.0 - a) * cx - b * cy, -b, a, b * cx + (1.0 - a) * cy]
}

pub fn apply(m: [f64; 6], x: f64, y: f64) -> (f64, f64) {
    (m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5])
}

pub fn invert([a, b, tx, c, d, ty]: [f64; 6]) -> [f64; 6] {
    let k = 1.0 / (a * d - b * c);
    [d * k, -b * k, (b * ty - d * tx) * k, -c * k, a * k, (c * tx - a * ty) * k]
}

/// Least-squares rotation + scale + shift that maps `src` onto `dst`.
pub fn similarity(src: &[[f64; 2]; 5], dst: &[[f64; 2]; 5]) -> [f64; 6] {
    let mean = |p: &[[f64; 2]; 5], i: usize| p.iter().map(|q| q[i]).sum::<f64>() / 5.0;
    let (sx, sy, dx, dy) = (mean(src, 0), mean(src, 1), mean(dst, 0), mean(dst, 1));
    let (mut a, mut b, mut n) = (0.0, 0.0, 0.0);
    for (s, d) in src.iter().zip(dst) {
        let (x, y, u, v) = (s[0] - sx, s[1] - sy, d[0] - dx, d[1] - dy);
        a += x * u + y * v;
        b += x * v - y * u;
        n += x * x + y * y;
    }
    let (a, b) = (a / n, b / n);
    [a, -b, dx - a * sx + b * sy, b, a, dy - b * sx - a * sy]
}

pub fn warp(src: &Img, inverse: [f64; 6], w: usize, h: usize, border: Border) -> Img {
    warp_within(src, [0, 0, src.w, src.h], inverse, w, h, border)
}

/// Bilinear warp. `inverse` maps output pixels to `src`; pixels outside `roi` (x0, y0, x1, y1) count as border.
pub fn warp_within(src: &Img, roi: [usize; 4], inverse: [f64; 6], w: usize, h: usize, border: Border) -> Img {
    let [x0, y0, x1, y1] = roi.map(|v| v as i32);
    let at = |x: i32, y: i32, c: usize| -> f32 {
        if border == Border::Zero && (x < x0 || y < y0 || x >= x1 || y >= y1) {
            return 0.0;
        }
        let (x, y) = (x.clamp(x0, x1 - 1) as usize, y.clamp(y0, y1 - 1) as usize);
        src.data[(y * src.w + x) * 3 + c] as f32
    };
    let mut out = Img::new(w, h);
    for (y, row) in out.data.chunks_exact_mut((w * 3).max(1)).enumerate() {
        let (mut sx, mut sy) = apply(inverse, 0.0, y as f64);
        for px in row.chunks_exact_mut(3) {
            let (ix, iy) = (sx.floor(), sy.floor());
            let (fx, fy) = ((sx - ix) as f32, (sy - iy) as f32);
            let (ix, iy) = (ix as i32, iy as i32);
            let w = [(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy];
            if ix >= x0 && iy >= y0 && ix + 1 < x1 && iy + 1 < y1 {
                // Fully inside: no border checks.
                let at = (iy as usize * src.w + ix as usize) * 3;
                let (top, bot) = (&src.data[at..at + 6], &src.data[at + src.w * 3..][..6]);
                for c in 0..3 {
                    let v = top[c] as f32 * w[0]
                        + top[c + 3] as f32 * w[1]
                        + bot[c] as f32 * w[2]
                        + bot[c + 3] as f32 * w[3];
                    px[c] = (v + 0.5) as u8;
                }
            } else {
                for (c, p) in px.iter_mut().enumerate() {
                    let v = at(ix, iy, c) * w[0]
                        + at(ix + 1, iy, c) * w[1]
                        + at(ix, iy + 1, c) * w[2]
                        + at(ix + 1, iy + 1, c) * w[3];
                    *p = (v + 0.5) as u8;
                }
            }
            sx += inverse[0];
            sy += inverse[3];
        }
    }
    out
}
