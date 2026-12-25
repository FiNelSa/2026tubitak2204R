//! Sosyal Gözlük: finds faces, recognises people and says their mood in Turkish.
mod audio;
mod bt;
mod camera;
mod config;
mod distance;
mod img;
mod mgmt;
mod models;
mod moodtest;
mod onnx_patch;
mod store;
mod stream;
#[cfg(test)]
mod tests;
mod tracker;
mod tts;
mod vision;
mod wifi;

use anyhow::{Context, Result, bail};
use config::*;
use img::Img;
use models::{Detector, EmotionModel, Enroller, Recognizer};
use ort::environment::Environment;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tracker::{EMOTIONS, Seen, Tracker};

const HELP: &str = "kullanım: emo <komut>
  run                 kamera + duygu + ses (emo.service)
  bt                  telefon uygulaması sunucusu (bt_server.service)
  cmd <satır>         tek bir telefon komutunu Bluetooth olmadan dener, ör. cmd LIST
  gen-voices          sounds/ klasörünü üretir (Wi-Fi gerekir)
  enroll [isim]       kişiyi fotoğraflar, sonra faces/ klasöründen herkesi yeniden öğrenir
  analyze <jpg>...    fotoğrafları inceler, JSON yazar
  replay <jpg>...     fotoğrafları kamera görüntüsü gibi işler, söylenecekleri yazar
Veri klasörü: EMO_HOME, yoksa çalışma klasörü.";

/// ONNX Runtime allows one environment per process, so it is created once and shared.
pub fn environment() -> Result<Environment> {
    static ENV: Mutex<Option<Environment>> = Mutex::new(None);
    let mut slot = ENV.lock().unwrap();
    if let Some(env) = &*slot {
        return Ok(env.clone());
    }
    // The official library sits next to the program (install.sh puts it there).
    let lib = match std::env::var_os("ORT_DYLIB_PATH") {
        Some(p) => PathBuf::from(p),
        None => std::env::current_exe()?.with_file_name("libonnxruntime.so"),
    };
    let env = ort::init_from(&lib)
        .with_context(|| format!("ONNX Runtime yüklenemedi: {}", lib.display()))?
        .with_name("emo")
        .build()?;
    env.set_log_level(ort::logging::LogLevel::Error);
    Ok(slot.insert(env).clone())
}

fn system_stopping() -> bool {
    std::process::Command::new("systemctl")
        .arg("is-system-running")
        .output()
        .is_ok_and(|o| o.stdout.starts_with(b"stopping"))
}

fn detect(base: &Path) -> Result<()> {
    let stop = Arc::new(AtomicBool::new(false));
    for signal in [signal_hook::consts::SIGINT, signal_hook::consts::SIGTERM] {
        signal_hook::flag::register(signal, stop.clone())?;
    }
    let camera = Arc::new(camera::Camera::open()?);
    let env = environment()?;
    let mut finder = vision::Finder::new(Detector::load(&env, base, THREADS)?);
    let mut recognizer = Recognizer::load(&env, base, THREADS)?;
    let mut emotion = EmotionModel::load(&env, THREADS)?;
    let mut db = store::FaceDb::open(base)?;
    println!("Tanınan kişiler: {:?}", db.names());

    let shared = stream::Shared::new(base)?;
    let stream_det = Detector::load(&env, base, 1)?;
    let (s, c, quit) = (shared.clone(), camera.clone(), stop.clone());
    let renderer = std::thread::spawn(move || stream::render_loop(&s, &c, stream_det, &quit));
    let s = shared.clone();
    std::thread::spawn(move || {
        if let Err(e) = stream::serve(s) {
            println!("Kamera ağ sunucusu başlatılamadı: {e}");
        }
    });

    let mut speaker = audio::Speaker::new(base);
    let mut tracker = Tracker::default();
    println!("Hazır. Kamera akışı: http://<pi-ip>:{STREAM_PORT}/stream");
    speaker.say_blocking("hazir");

    let (clock, mut seq) = (Instant::now(), 0);
    while !stop.load(Relaxed) {
        let start = Instant::now();
        let Some((n, jpeg)) = camera.next(seq) else {
            println!("Kamera yanıt vermiyor, yeniden başlatılıyor");
            std::process::exit(1); // systemd starts it again
        };
        seq = n;
        let scan = scan(base, &jpeg, &mut finder, &mut recognizer, &mut emotion, &mut db, &mut tracker, clock.elapsed().as_secs_f64());
        match scan {
            Ok((scan, largest)) => {
                shared.set_labels(scan.live, finder.angle);
                shared.set_mood(largest);
                announce(&mut speaker, &mut tracker, &scan.pending);
            }
            Err(e) => println!("analiz hatası: {e:#}"),
        }
        while !stop.load(Relaxed) && start.elapsed().as_secs_f64() < PERIOD {
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    let _ = renderer.join(); // exiting while a model runs makes ONNX Runtime fail
    println!("Kapatıldı.");
    if system_stopping() {
        speaker.say_blocking("kapaniyor");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn scan(
    base: &Path,
    jpeg: &[u8],
    finder: &mut vision::Finder,
    recognizer: &mut Recognizer,
    emotion: &mut EmotionModel,
    db: &mut store::FaceDb,
    tracker: &mut Tracker,
    now: f64,
) -> Result<(tracker::Scan, Option<tracker::Probs>)> {
    let start = Instant::now();
    let frame = Img::decode(jpeg, None)?;
    let before = finder.angle;
    let mut found = finder.find(&frame)?;
    if finder.angle != before {
        println!("Kamera açısı: {}°", finder.angle);
    }
    let max = distance::read_max_distance(base);
    let metres = |f: &vision::Found| FOCAL_PX * FACE_WIDTH_M / f.width;
    found.retain(|f| metres(f) <= max);
    found.sort_by(|a, b| a.bbox[0].total_cmp(&b.bbox[0]));

    // Two models with two threads each: together they use the Pi's four cores.
    let (moods, who) = std::thread::scope(|s| {
        let moods = s.spawn(|| found.iter().map(|f| emotion.probs(&f.crop)).collect::<Vec<_>>());
        let who: Result<Vec<_>> = found.iter().map(|f| recognizer.embed(&f.small, &f.face)).collect();
        (moods.join().unwrap(), who)
    });
    let moods: Vec<_> = moods.into_iter().map(|m| m.inspect_err(|e| println!("duygu hatası: {e:#}")).ok()).collect();
    let mut seen = vec![];
    for (f, v) in found.iter().zip(who?) {
        seen.push(Seen { name: db.identify(&v), bbox: f.bbox, area: f.area });
    }
    let scan = tracker.scan(now, seen, |i| moods[i]);
    let largest = (0..found.len()).max_by(|a, b| found[*a].area.total_cmp(&found[*b].area));
    for l in &scan.live {
        let far = found.iter().find(|f| f.bbox == l.bbox).map_or(0.0, metres);
        println!("{} {far:.1}m {} %{:.0} ({} ms)", l.key, l.emotion, l.conf, start.elapsed().as_millis());
    }
    Ok((scan, largest.and_then(|i| moods[i])))
}

fn announce(speaker: &mut audio::Speaker, tracker: &mut Tracker, pending: &[tracker::Announcement]) {
    let words = sentence(pending, |w| speaker.has(w));
    if !words.is_empty() && speaker.speak(&words) {
        tracker.mark_spoken(pending);
    }
}

/// The sound files that say `pending`. Names without a sound are left out.
fn sentence(pending: &[tracker::Announcement], has: impl Fn(&str) -> bool) -> Vec<String> {
    let mut words = vec![];
    for a in pending {
        let who = a.name.as_ref().map_or("bilinmiyor".into(), |n| format!("name_{n}"));
        words.extend([who].into_iter().filter(|w| has(w)));
        words.extend(a.emotion.map(String::from));
    }
    words
}

/// Treats the photos as one scan after another and prints what would be said, without sound.
fn replay(base: &Path, paths: &[String]) -> Result<()> {
    let env = environment()?;
    let mut finder = vision::Finder::new(Detector::load(&env, base, THREADS)?);
    let mut recognizer = Recognizer::load(&env, base, THREADS)?;
    let mut emotion = EmotionModel::load(&env, THREADS)?;
    let mut db = store::FaceDb::open(base)?;
    let (mut tracker, mut last) = (Tracker::default(), f64::MIN);
    for (i, path) in paths.iter().enumerate() {
        let (jpeg, now) = (std::fs::read(path)?, i as f64 * PERIOD);
        let (scan, _) =
            scan(base, &jpeg, &mut finder, &mut recognizer, &mut emotion, &mut db, &mut tracker, now)?;
        let words = sentence(&scan.pending, |_| true);
        if !words.is_empty() && now - last >= SPEAK_GAP {
            println!("SÖYLENİR {i}: {}", words.join(" "));
            tracker.mark_spoken(&scan.pending);
            last = now;
        }
    }
    Ok(())
}

/// One JSON line per photo; tests/rotation.py scores it.
fn analyze(base: &Path, paths: &[String]) -> Result<()> {
    let env = environment()?;
    let mut models = Enroller::load(&env, base)?;
    let detector = Detector::load(&env, base, THREADS)?;
    let mut finder = vision::Finder::new(detector);
    let mut emotion = EmotionModel::load(&env, THREADS)?;
    let mut db = store::FaceDb::open(base)?;
    for path in paths {
        let frame = Img::decode(&std::fs::read(path)?, None)?;
        let start = Instant::now();
        let mut faces = vec![];
        // Like a camera that was just turned: scan until the angle is found.
        finder = vision::Finder::new(finder.det);
        let (mut found, mut scans) = (vec![], 0);
        while found.is_empty() && scans < vision::SEARCH.len() {
            found = finder.find(&frame)?;
            scans += 1;
        }
        for f in found {
            let v = models.recognizer.embed(&f.small, &f.face)?;
            let probs = emotion.probs(&f.crop)?;
            let probs: serde_json::Map<_, _> =
                EMOTIONS.iter().zip(probs).map(|(e, p)| (e.to_string(), json!(p))).collect();
            faces.push(json!({"bbox": f.bbox, "name": db.identify(&v), "probs": probs, "embedding": v}));
        }
        let ms = start.elapsed().as_millis();
        println!("{}", json!({"path": path, "ms": ms as u64, "scans": scans, "angle": finder.angle, "faces": faces}));
    }
    Ok(())
}

fn main() -> Result<()> {
    let base = match std::env::var_os("EMO_HOME") {
        Some(p) => PathBuf::from(p),
        None => std::env::current_dir()?,
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("run") => detect(&base),
        Some("bt") => bt::serve(&base),
        Some("cmd") => {
            // SHUTDOWN and UPDATE only answer here: the server does the rest after replying.
            println!("{}", bt::handle(&base, &args[1..].join(" ")));
            Ok(())
        }
        Some("gen-voices") => tts::generate_all(&base),
        Some("enroll") => mgmt::enroll_cli(&base, args.get(1).map(String::as_str)),
        Some("analyze") => analyze(&base, &args[1..]),
        Some("replay") => replay(&base, &args[1..]),
        _ => bail!("{HELP}"),
    }
}
