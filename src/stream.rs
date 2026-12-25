//! Live camera and photo gallery over Wi-Fi (HTTP, port 8080).
//!
//! There is no password: anyone on the same network can use it, exactly like the Python version.
use crate::camera::Camera;
use crate::config::{STREAM_DETECT_W, STREAM_PORT};
use crate::img::Img;
use crate::mgmt;
use crate::models::{Detector, iou};
use crate::store::{FaceDb, safe_component};
use crate::tracker::Live;
use crate::vision::{photos, poses};
use ab_glyph::{Font, FontVec, ScaleFont, point};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use zune_jpeg::zune_core::options::JpegScale;

const MAX_CLIENTS: usize = 32;

#[derive(Default)]
struct Output {
    seq: u64,
    jpeg: Arc<Vec<u8>>,
    made: Option<Instant>,
    wanted: bool,
}

pub struct Shared {
    base: PathBuf,
    labels: Mutex<Option<(Instant, Vec<Live>)>>,
    /// How the camera is turned, found by the scan loop.
    angle: AtomicI32,
    output: Mutex<Output>,
    changed: Condvar,
    clients: AtomicUsize,
}

impl Shared {
    pub fn new(base: &Path) -> Arc<Self> {
        Arc::new(Shared {
            base: base.into(),
            labels: Mutex::default(),
            angle: AtomicI32::new(0),
            output: Mutex::default(),
            changed: Condvar::new(),
            clients: AtomicUsize::new(0),
        })
    }

    pub fn set_labels(&self, live: Vec<Live>, angle: i32) {
        self.angle.store(angle, Relaxed);
        *self.labels.lock().unwrap() = Some((Instant::now(), live));
    }

    /// Asks the render loop for pictures and waits for one newer than `after`.
    fn picture(&self, after: u64) -> Option<(u64, Arc<Vec<u8>>)> {
        let mut out = self.output.lock().unwrap();
        out.wanted = true;
        self.changed.notify_all();
        let fresh = |o: &Output| o.seq > after && o.made.is_some_and(|t| t.elapsed() < Duration::from_secs(1));
        let (out, _) = self.changed.wait_timeout_while(out, Duration::from_millis(2500), |o| !fresh(o)).unwrap();
        fresh(&out).then(|| (out.seq, out.jpeg.clone()))
    }
}

/// For each box, the index of the label it overlaps best; every label is used once at most.
pub fn match_labels(boxes: &[[f64; 4]], labels: &[[f64; 4]]) -> Vec<Option<usize>> {
    let mut pairs: Vec<(f64, usize, usize)> = vec![];
    for (b, x) in boxes.iter().enumerate() {
        pairs.extend(labels.iter().enumerate().map(|(l, y)| (iou(*x, *y), b, l)).filter(|p| p.0 >= 0.3));
    }
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut out = vec![None; boxes.len()];
    for (_, b, l) in pairs {
        if out[b].is_none() && !out.contains(&Some(l)) {
            out[b] = Some(l);
        }
    }
    out
}

fn turkish(emotion: &str) -> &str {
    match emotion {
        "happy" => "Mutlu",
        "sad" => "Üzgün",
        "angry" => "Kızgın",
        "surprise" => "Şaşkın",
        "fear" => "Korkmuş",
        "disgust" => "Tiksinmiş",
        _ => "Nötr",
    }
}

fn draw_label(img: &mut Img, font: &FontVec, text: &str, x: i32, y: i32) {
    let scale = 26.0 * font.height_unscaled() / font.units_per_em().unwrap_or(1000.0);
    let scaled = font.as_scaled(scale);
    let width: f32 = text.chars().map(|c| scaled.h_advance(font.glyph_id(c))).sum();
    let top = if y >= 40 { y - 34 } else { y + 2 };
    img.fill_rect(x, top, x + width as i32 + 12, top + 34, [0, 0, 0]);
    let mut pen = x as f32 + 6.0;
    let baseline = top as f32 + 2.0 + scaled.ascent();
    for c in text.chars() {
        let id = font.glyph_id(c);
        if let Some(outline) = font.outline_glyph(id.with_scale_and_position(scale, point(pen, baseline))) {
            let origin = outline.px_bounds().min;
            outline.draw(|gx, gy, cover| {
                let (px, py) = (origin.x as i32 + gx as i32, origin.y as i32 + gy as i32);
                if (0..img.w as i32).contains(&px) && (0..img.h as i32).contains(&py) {
                    let at = (py as usize * img.w + px as usize) * 3;
                    img.data[at..at + 3].fill((cover.min(1.0) * 255.0) as u8);
                }
            });
        }
        pen += scaled.h_advance(id);
    }
}

fn render(shared: &Shared, det: &mut Detector, font: Option<&FontVec>, jpeg: &[u8]) -> Result<Vec<u8>> {
    let mut img = Img::decode(jpeg, Some(JpegScale::Half))?;
    let small = img.resize(STREAM_DETECT_W, img.h * STREAM_DETECT_W / img.w);
    let area = small.w * small.h.next_multiple_of(32);
    let faces = poses(det, &small, shared.angle.load(Relaxed), area)?;
    let boxes: Vec<[f64; 4]> = faces.iter().map(|f| f.bounds(small.w, small.h)).collect();
    let live = match &*shared.labels.lock().unwrap() {
        Some((t, live)) if t.elapsed() < Duration::from_secs(5) => live.clone(),
        _ => vec![],
    };
    let matches = match_labels(&boxes, &live.iter().map(|l| l.bbox).collect::<Vec<_>>());
    let pixels: Vec<[i32; 4]> = boxes
        .iter()
        .map(|b| [b[0] * img.w as f64, b[1] * img.h as f64, b[2] * img.w as f64, b[3] * img.h as f64].map(|v| v as i32))
        .collect();
    for (b, m) in pixels.iter().zip(&matches) {
        let (thick, color) = if m.is_some() { (3, [0, 200, 0]) } else { (2, [180, 180, 0]) };
        img.outline(*b, thick, color);
    }
    for (b, m) in pixels.iter().zip(&matches) {
        if let (Some(l), Some(font)) = (m.map(|i| &live[i]), font) {
            let text = format!("{}, {}", l.person.as_deref().unwrap_or("Bilinmiyor"), turkish(l.emotion));
            draw_label(&mut img, font, &text, b[0], b[1]);
        }
    }
    img.encode(65)
}

/// Draws one picture per request, at most 10 per second; idle when nobody is watching.
pub fn render_loop(shared: &Shared, camera: &Camera, mut det: Detector, stop: &AtomicBool) {
    let font = std::fs::read("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
        .ok()
        .and_then(|b| FontVec::try_from_vec(b).ok());
    let mut seq = 0;
    while !stop.load(Relaxed) {
        let out = shared.output.lock().unwrap();
        let (mut out, _) = shared.changed.wait_timeout_while(out, Duration::from_millis(500), |o| !o.wanted).unwrap();
        if !std::mem::take(&mut out.wanted) {
            continue;
        }
        drop(out);
        let start = Instant::now();
        let Some((n, jpeg)) = camera.next(seq) else { continue };
        seq = n;
        match render(shared, &mut det, font.as_ref(), &jpeg) {
            Ok(jpeg) => {
                let mut out = shared.output.lock().unwrap();
                (out.seq, out.jpeg, out.made) = (out.seq + 1, Arc::new(jpeg), Some(Instant::now()));
                shared.changed.notify_all();
            }
            Err(e) => println!("Akış karesi atlandı: {e}"),
        }
        std::thread::sleep(Duration::from_millis(100).saturating_sub(start.elapsed()));
    }
}

// ---------- HTTP ----------

fn unquote(s: &str) -> Option<String> {
    let (b, mut out, mut i) = (s.as_bytes(), vec![], 0);
    while i < b.len() {
        if b[i] == b'%' {
            out.push(u8::from_str_radix(s.get(i + 1..i + 3)?, 16).ok()?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// Splits /faces/<name>[/<photo>.jpg]; None for anything that is not strictly inside faces/.
pub fn photo_target(_base: &Path, url: &str) -> Option<(String, Option<String>)> {
    let path = url.split('?').next()?.strip_prefix("/faces/")?;
    let parts = path.split('/').map(|p| unquote(p).filter(|p| safe_component(p))).collect::<Option<Vec<_>>>()?;
    match &parts[..] {
        [name] => Some((name.clone(), None)),
        [name, file] if file.ends_with(".jpg") => Some((name.clone(), Some(file.clone()))),
        _ => None,
    }
}

fn respond(s: &mut TcpStream, code: &str, kind: &str, body: &[u8]) -> Result<()> {
    write!(
        s,
        "HTTP/1.1 {code}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    Ok(s.write_all(body)?)
}

fn respond_json(s: &mut TcpStream, code: &str, v: &Value) -> Result<()> {
    respond(s, code, "application/json; charset=utf-8", v.to_string().as_bytes())
}

fn faces(shared: &Shared, s: &mut TcpStream, method: &str, url: &str) -> Result<()> {
    let base = &shared.base;
    let missing = json!({"error": "not found"});
    let Some((name, file)) = photo_target(base, url) else { return respond_json(s, "404 Not Found", &missing) };
    let dir = base.join("faces").join(&name);
    let Some(file) = file else {
        if method != "GET" || !dir.is_dir() {
            return respond_json(s, "404 Not Found", &missing);
        }
        let names = photos(&dir);
        let names: Vec<_> = names.iter().filter_map(|p| p.file_name()?.to_str()).collect();
        return respond_json(s, "200 OK", &json!(names));
    };
    let path = dir.join(&file);
    if !path.is_file() {
        return respond_json(s, "404 Not Found", &missing);
    }
    if method == "GET" {
        return respond(s, "200 OK", "image/jpeg", &std::fs::read(path)?);
    }
    std::fs::remove_file(path)?;
    let left = mgmt::rebuild_after_delete(base, &name)?;
    println!("Fotoğraf silindi: {name}/{file} (kalan: {left})");
    respond_json(s, "200 OK", &json!({"photos": left, "exists": FaceDb::open(base)?.contains(&name)}))
}

fn client(shared: &Shared, mut s: TcpStream) -> Result<()> {
    s.set_read_timeout(Some(Duration::from_secs(10)))?;
    s.set_write_timeout(Some(Duration::from_secs(10)))?;
    let mut lines = BufReader::new(s.try_clone()?.take(16 * 1024)).lines();
    let request = lines.next().context("boş istek")??;
    for line in lines {
        if line?.is_empty() {
            break;
        }
    }
    let mut words = request.split(' ');
    let (method, url) = (words.next().unwrap_or(""), words.next().unwrap_or("/"));
    match (method, url) {
        ("GET" | "DELETE", u) if u == "/faces" || u.starts_with("/faces/") => faces(shared, &mut s, method, u),
        ("GET", "/frame.jpg" | "/frame") => match shared.picture(0) {
            Some((_, jpeg)) => respond(&mut s, "200 OK", "image/jpeg", &jpeg),
            None => respond(&mut s, "503 Service Unavailable", "text/plain", b""),
        },
        ("GET", "/stream") => {
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n")?;
            let mut seq = 0;
            loop {
                let Some((n, jpeg)) = shared.picture(seq) else { continue };
                seq = n;
                write!(s, "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n", jpeg.len())?;
                s.write_all(&jpeg)?;
                s.write_all(b"\r\n")?;
            }
        }
        ("GET", _) => respond(
            &mut s,
            "200 OK",
            "text/html; charset=utf-8",
            b"<!doctype html><title>Sosyal Gozluk kamera</title><img src=/stream style='width:100%;background:#000'>",
        ),
        _ => respond(&mut s, "501 Not Implemented", "text/plain", b""),
    }
}

/// Runs `work` while `/frame.jpg` answers with pictures from `frame`. Taking photos stops the
/// detector and its server, so this is how the phone still sees the camera meanwhile.
pub fn with_preview<T>(
    listener: std::io::Result<TcpListener>,
    frame: impl Fn() -> Option<Vec<u8>> + Sync,
    work: impl FnOnce() -> T,
) -> T {
    /// Also stops the server if `work` panics; otherwise the scope would wait forever.
    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Relaxed);
        }
    }
    let listener = match listener.and_then(|l| l.set_nonblocking(true).map(|()| l)) {
        Ok(l) => l,
        Err(e) => {
            println!("Önizleme başlatılamadı: {e}"); // the photos matter more
            return work();
        }
    };
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let _stop = Stop(&done);
        // The port is free again once the scope ends, before the detector restarts and needs it.
        scope.spawn(|| {
            let listener = listener;
            while !done.load(Relaxed) {
                match listener.accept() {
                    Ok((s, _)) => drop(preview_client(s, &frame)), // the phone simply asks again
                    Err(_) => std::thread::sleep(Duration::from_millis(20)),
                }
            }
        });
        work()
    })
}

fn preview_client(mut s: TcpStream, frame: impl Fn() -> Option<Vec<u8>>) -> Result<()> {
    s.set_nonblocking(false)?;
    s.set_read_timeout(Some(Duration::from_secs(1)))?;
    s.set_write_timeout(Some(Duration::from_secs(1)))?;
    let mut lines = BufReader::new(s.try_clone()?.take(16 * 1024)).lines();
    let request = lines.next().context("boş istek")??;
    for line in lines {
        if line?.is_empty() {
            break;
        }
    }
    let wanted = request.starts_with("GET /frame.jpg ");
    match wanted.then(frame).flatten() {
        Some(jpeg) => respond(&mut s, "200 OK", "image/jpeg", &jpeg),
        None => respond(&mut s, "503 Service Unavailable", "text/plain", b""),
    }
}

pub fn serve(shared: Arc<Shared>) -> Result<()> {
    let listener = TcpListener::bind(("0.0.0.0", STREAM_PORT))?;
    for s in listener.incoming().flatten() {
        if shared.clients.load(Relaxed) >= MAX_CLIENTS {
            continue;
        }
        shared.clients.fetch_add(1, Relaxed);
        let shared = shared.clone();
        std::thread::spawn(move || {
            // A phone that hangs up (an I/O error) is normal; anything else is worth a log line.
            if let Err(e) = client(&shared, s)
                && !e.is::<std::io::Error>()
            {
                println!("HTTP hatası: {e:#}");
            }
            shared.clients.fetch_sub(1, Relaxed);
        });
    }
    Ok(())
}
