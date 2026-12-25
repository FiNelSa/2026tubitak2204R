//! The neural networks for faces: YuNet (find them), SFace (who is it), HSEmotion (mood).
use crate::config::{ENROLL_SCORE_THR, THREADS};
use crate::img::{Border, Img, invert, similarity, warp};
use crate::onnx_patch::patch;
use crate::tracker::Probs;
use anyhow::{Context, Result, ensure};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::TensorRef;
use std::path::Path;
use std::process::Command;

pub const ZOO: &str = "https://github.com/opencv/opencv_zoo/raw/main/models";
const YUNET: &str = "face_detection_yunet_2023mar.onnx";
const SFACE: &str = "face_recognition_sface_2021dec.onnx";
const EMOTION: &str = "enet_b0_8_va_mtl.onnx";

/// Landmarks: right eye, left eye, nose, right and left mouth corner.
#[derive(Clone, Debug)]
pub struct Face {
    pub bbox: [f32; 4],
    pub marks: [[f32; 2]; 5],
    pub score: f32,
}

/// cls, obj, bbox, kps for one stride.
pub type Level = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

pub fn decode_yunet(levels: &[Level; 3], w: usize, h: usize, threshold: f32) -> Vec<Face> {
    let mut faces = vec![];
    for ((cls, obj, bbox, kps), stride) in levels.iter().zip([8, 16, 32]) {
        let (cols, s) = (w / stride, stride as f32);
        for i in 0..cols * (h / stride) {
            let score = (cls[i].clamp(0.0, 1.0) * obj[i].clamp(0.0, 1.0)).sqrt();
            if score < threshold {
                continue;
            }
            let (c, r) = ((i % cols) as f32, (i / cols) as f32);
            let b = &bbox[i * 4..][..4];
            let (bw, bh) = (b[2].exp() * s, b[3].exp() * s);
            faces.push(Face {
                bbox: [(c + b[0]) * s - bw / 2.0, (r + b[1]) * s - bh / 2.0, bw, bh],
                marks: std::array::from_fn(|n| [(kps[i * 10 + 2 * n] + c) * s, (kps[i * 10 + 2 * n + 1] + r) * s]),
                score,
            });
        }
    }
    faces
}

pub fn nms(mut faces: Vec<Face>, max_iou: f32) -> Vec<Face> {
    faces.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Face> = vec![];
    for f in faces {
        // OpenCV compares whole-pixel boxes.
        let rect = |f: &Face| f.bbox.map(|v| v.trunc() as f64);
        if kept.iter().all(|k| iou(rect(k), rect(&f)) <= max_iou as f64) {
            kept.push(f);
        }
    }
    kept
}

pub fn iou(a: [f64; 4], b: [f64; 4]) -> f64 {
    let overlap = |i: usize| ((a[i] + a[i + 2]).min(b[i] + b[i + 2]) - a[i].max(b[i])).max(0.0);
    let inter = overlap(0) * overlap(1);
    let union = a[2] * a[3] + b[2] * b[3] - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

pub fn load(
    env: &Environment,
    path: &Path,
    url: &str,
    threads: usize,
    prepare: fn(&[u8]) -> Result<Vec<u8>>,
) -> Result<Session> {
    if !path.exists() {
        println!("indiriliyor: {}", path.display());
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let part = path.with_extension("part");
        // Give up on a dead connection instead of holding up the start.
        let limits = ["-fsSL", "--retry", "3", "--connect-timeout", "10", "--speed-time", "20", "-o"];
        let ok = Command::new("curl").args(limits).arg(&part).arg(url).status()?;
        ensure!(ok.success(), "model indirilemedi: {url}");
        std::fs::rename(part, path)?;
    }
    let model = prepare(&std::fs::read(path)?).with_context(|| path.display().to_string())?;
    let builder = Session::builder(env)?;
    let builder = builder.with_intra_threads(threads).map_err(|e| anyhow::anyhow!("{e}"))?;
    // Spinning threads would keep the CPU busy (and hot) between runs.
    let mut builder = builder.with_intra_op_spinning(false).map_err(|e| anyhow::anyhow!("{e}"))?;
    builder.commit_from_memory(&model).with_context(|| path.display().to_string())
}

/// Planar float tensor; `bgr` reverses the channel order. Pads right/bottom with zeros up to `w` x `h`.
fn planar(img: &Img, w: usize, h: usize, bgr: bool, map: impl Fn(usize, u8) -> f32) -> Vec<f32> {
    let mut t = vec![0f32; w * h * 3];
    for (c, plane) in t.chunks_exact_mut(w * h).enumerate() {
        let src = if bgr { 2 - c } else { c };
        for (row, line) in plane.chunks_exact_mut(w).zip(img.data.chunks_exact(img.w * 3)) {
            for (v, px) in row.iter_mut().zip(line.chunks_exact(3)) {
                *v = map(c, px[src]);
            }
        }
    }
    t
}

pub struct Detector(Session);

impl Detector {
    pub fn load(env: &Environment, base: &Path, threads: usize) -> Result<Self> {
        let url = format!("{ZOO}/face_detection_yunet/{YUNET}");
        Ok(Detector(load(env, &base.join(YUNET), &url, threads, |m| patch(m, "input", true))?))
    }

    pub fn detect(&mut self, img: &Img, threshold: f32) -> Result<Vec<Face>> {
        if img.w == 0 || img.h == 0 {
            return Ok(vec![]);
        }
        let (w, h) = (img.w.next_multiple_of(32), img.h.next_multiple_of(32));
        let input = planar(img, w, h, true, |_, v| v as f32);
        let out = self.0.run(ort::inputs!["input" => TensorRef::from_array_view(([1, 3, h, w], &*input))?])?;
        let get = |name: &str, stride: usize| -> Result<Vec<f32>> {
            Ok(out[format!("{name}_{stride}").as_str()].try_extract_tensor::<f32>()?.1.to_vec())
        };
        let level = |s| -> Result<Level> { Ok((get("cls", s)?, get("obj", s)?, get("bbox", s)?, get("kps", s)?)) };
        Ok(nms(decode_yunet(&[level(8)?, level(16)?, level(32)?], w, h, threshold), 0.3))
    }
}

pub struct Recognizer(Session);

impl Recognizer {
    pub fn load(env: &Environment, base: &Path, threads: usize) -> Result<Self> {
        let url = format!("{ZOO}/face_recognition_sface/{SFACE}");
        Ok(Recognizer(load(env, &base.join(SFACE), &url, threads, |m| patch(m, "data", false))?))
    }

    /// Unit-length embedding of a face, aligned to SFace's reference landmarks.
    pub fn embed(&mut self, img: &Img, face: &Face) -> Result<Vec<f32>> {
        const REF: [[f64; 2]; 5] =
            [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];
        let marks = face.marks.map(|p| p.map(f64::from));
        let aligned = warp(img, invert(similarity(&marks, &REF)), 112, 112, Border::Zero);
        let input = planar(&aligned, 112, 112, false, |_, v| v as f32);
        let out = self.0.run(ort::inputs!["data" => TensorRef::from_array_view(([1usize, 3, 112, 112], &*input))?])?;
        let v = out[0].try_extract_tensor::<f32>()?.1;
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        ensure!(norm > 0.0, "boş yüz vektörü");
        Ok(v.iter().map(|x| x / norm).collect())
    }
}

pub struct EmotionModel(Session);

impl EmotionModel {
    pub fn load(env: &Environment, threads: usize) -> Result<Self> {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
        let url = format!(
            "https://github.com/HSE-asavchenko/face-emotion-recognition/raw/main/models/affectnet_emotions/onnx/{EMOTION}"
        );
        let path = Path::new(&home).join(".hsemotion").join(EMOTION);
        Ok(EmotionModel(load(env, &path, &url, threads, |m| Ok(m.to_vec()))?))
    }

    pub fn probs(&mut self, face: &Img) -> Result<Probs> {
        const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
        const STD: [f32; 3] = [0.229, 0.224, 0.225];
        let input = planar(&face.resize(224, 224), 224, 224, false, |c, v| (v as f32 / 255.0 - MEAN[c]) / STD[c]);
        let out = self.0.run(ort::inputs!["input" => TensorRef::from_array_view(([1usize, 3, 224, 224], &*input))?])?;
        let s = out[0].try_extract_tensor::<f32>()?.1;
        // The last two outputs, valence and arousal, are not used.
        ensure!(s.len() == 10, "beklenmeyen çıktı boyutu: {}", s.len());
        let s = &s[..8];
        // Model order: Anger, Contempt (unused), Disgust, Fear, Happiness, Neutral, Sadness, Surprise.
        let max = s.iter().copied().fold(f32::MIN, f32::max);
        let e = [4, 6, 0, 7, 3, 2, 5].map(|i: usize| ((s[i] - max) as f64).exp());
        let total: f64 = e.iter().sum();
        Ok(e.map(|v| v * 100.0 / total))
    }
}

/// Loads YuNet + SFace for enrolling. Emotion is not needed there.
pub struct Enroller {
    pub detector: Detector,
    pub recognizer: Recognizer,
}

impl Enroller {
    pub fn load(env: &Environment, base: &Path) -> Result<Self> {
        Ok(Enroller {
            detector: Detector::load(env, base, THREADS)?,
            recognizer: Recognizer::load(env, base, THREADS)?,
        })
    }

    /// Embedding of a photo that shows exactly one face, at any 90-degree rotation.
    pub fn embed_photo(&mut self, photo: &Img) -> Result<Option<Vec<f32>>> {
        let (img, faces) = crate::vision::auto_rotate(&mut self.detector, photo, ENROLL_SCORE_THR)?;
        match &faces[..] {
            [one] => Ok(Some(self.recognizer.embed(&img, one)?)),
            _ => Ok(None),
        }
    }

    /// Embeddings of every usable .jpg in `dir`.
    pub fn embed_folder(&mut self, dir: &Path) -> Result<Vec<Vec<f32>>> {
        let mut out = vec![];
        for path in crate::vision::photos(dir) {
            match std::fs::read(&path).map_err(Into::into).and_then(|b| Img::decode(&b, None)) {
                Ok(img) => match self.embed_photo(&img)? {
                    Some(v) => out.push(v),
                    None => println!("atlandı (tam 1 yüz gerekli): {}", path.display()),
                },
                Err(e) => println!("atlandı ({e}): {}", path.display()),
            }
        }
        Ok(out)
    }
}
