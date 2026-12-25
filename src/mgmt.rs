//! Face management used by the phone app. Everything that changes data makes a backup first.
use crate::camera::Camera;
use crate::config::{SCORE_THR, STREAM_PORT};
use crate::img::Img;
use crate::models::{Detector, Enroller};
use crate::store::{FaceDb, safe_component, valid_name};
use crate::vision::{best_angle, photos, shrink};
use crate::{stream, tts, wifi};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use zune_jpeg::zune_core::options::JpegScale;

fn service_active() -> bool {
    Command::new("systemctl").args(["is-active", "--quiet", "emo"]).status().is_ok_and(|s| s.success())
}

/// Allowed without a password by the sudoers rule in systemd/sudoers.
fn systemctl(action: &str) -> Result<()> {
    let out = Command::new("sudo").args(["-n", "/usr/bin/systemctl", action, "emo"]).output()?;
    ensure!(out.status.success(), "emo {action} basarisiz: {}", String::from_utf8_lossy(&out.stderr).trim());
    Ok(())
}

pub fn restart() -> Result<String> {
    systemctl("restart")?;
    Ok("emo yeniden baslatildi".into())
}

/// Runs `work` while the detector is stopped (it owns the camera) and always starts it again.
fn while_stopped<T>(work: impl FnOnce() -> Result<T>) -> Result<T> {
    let was_active = service_active();
    if was_active {
        systemctl("stop")?;
    }
    let result = work();
    if was_active {
        systemctl("start")?;
    }
    result
}

// ---------- power and updates ----------

/// Work that ends the connection to the phone, so it starts after the phone got its answer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Afterwards {
    PowerOff,
    InstallUpdate,
}

impl Afterwards {
    /// These must match the rules in systemd/sudoers.
    fn args(self) -> &'static [&'static str] {
        match self {
            Afterwards::PowerOff => &["/usr/bin/systemctl", "poweroff"],
            Afterwards::InstallUpdate => &["/usr/bin/systemctl", "start", "--no-block", "emo-update"],
        }
    }

    fn check_allowed(self) -> Result<()> {
        let ok = Command::new("sudo").args(["-n", "-l"]).args(self.args()).output()?.status.success();
        ensure!(ok, "izin yok; Pi'de bir kez çalıştırın: bash ~/app-rust/bin/update.sh");
        Ok(())
    }

    pub fn start(self) -> Result<()> {
        let out = Command::new("sudo").arg("-n").args(self.args()).output()?;
        ensure!(out.status.success(), "{self:?}: {}", String::from_utf8_lossy(&out.stderr).trim());
        Ok(())
    }

    /// What to do once `reply` to the command `cmd` has been sent.
    pub fn for_reply(cmd: &str, reply: &str) -> Option<Self> {
        match cmd.to_uppercase().as_str() {
            "SHUTDOWN" if reply.starts_with("OK") => Some(Afterwards::PowerOff),
            "UPDATE" if reply.starts_with("OK") && reply != "OK current" => Some(Afterwards::InstallUpdate),
            _ => None,
        }
    }
}

pub fn shutdown() -> Result<String> {
    Afterwards::PowerOff.check_allowed()?;
    Ok("kapatiliyor".into())
}

/// The commit this program was built from, shortened; "local" for a build made on the Pi.
fn version() -> String {
    let read = || std::fs::read_to_string(std::env::current_exe().ok()?.with_file_name("VERSION")).ok();
    short(&read().unwrap_or_default())
}

fn short(version: &str) -> String {
    version.trim().chars().take(7).collect()
}

/// Downloads and checks the newest build. Answers "current" or the version that will be installed.
pub fn update() -> Result<String> {
    ensure!(!wifi::local_ip().is_empty(), "Pi Wi-Fi'ye bağlı değil");
    Afterwards::InstallUpdate.check_allowed()?;
    let script = std::env::current_exe()?.with_file_name("update.sh");
    let out = Command::new("bash").arg(script).arg("fetch").output()?;
    let last = |b: &[u8]| String::from_utf8_lossy(b).lines().last().unwrap_or("").to_string();
    ensure!(out.status.success(), "güncelleme indirilemedi: {}", last(&out.stderr));
    Ok(short(&last(&out.stdout)))
}

// ---------- backups ----------

fn copy_dir(from: &Path, to: &Path) -> Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir(&entry.path(), &target)?;
        } else {
            fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

pub fn backup(base: &Path) -> Result<String> {
    let time = chrono::Local::now().format("%Y%m%d-%H%M%S").to_string();
    let name = format!("faces-{time}");
    let dest = base.join("backups").join(&name);
    fs::create_dir_all(&dest)?;
    if base.join("faces.json").exists() {
        fs::copy(base.join("faces.json"), dest.join("faces.json"))?;
    }
    if base.join("faces").exists() {
        copy_dir(&base.join("faces"), &dest.join("faces"))?;
    }
    let meta = json!({"time": time, "service_was_active": service_active()});
    fs::write(dest.join("meta.json"), meta.to_string())?;
    Ok(name)
}

/// The ten newest backups, oldest first.
pub fn backups(base: &Path) -> Vec<String> {
    let mut v: Vec<String> = fs::read_dir(base.join("backups"))
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    v.sort();
    v.split_off(v.len().saturating_sub(10))
}

pub fn restore(base: &Path, name: &str) -> Result<()> {
    let src = base.join("backups").join(name);
    if src.join("faces").exists() {
        // Copy completely first, then swap, so a failed copy loses nothing.
        let (live, staged) = (base.join("faces"), base.join("faces.restore"));
        if staged.exists() {
            fs::remove_dir_all(&staged)?;
        }
        copy_dir(&src.join("faces"), &staged)?;
        if live.exists() {
            fs::remove_dir_all(&live)?;
        }
        fs::rename(staged, live)?;
    }
    if src.join("faces.json").exists() {
        let tmp = base.join("faces.tmp");
        fs::copy(src.join("faces.json"), &tmp)?;
        fs::rename(tmp, base.join("faces.json"))?;
    }
    Ok(())
}

pub fn rollback(base: &Path, name: Option<&str>) -> Result<String> {
    let name = match name {
        Some(n) => n.to_string(),
        None => backups(base).pop().context("no backups")?,
    };
    ensure!(safe_component(&name) && base.join("backups").join(&name).is_dir(), "backup {name} not found");
    while_stopped(|| restore(base, &name))?;
    Ok(format!("rolled back to {name}"))
}

// ---------- camera ----------

/// Takes `count` photos two seconds apart, turned upright, into faces/<name>/. The phone can watch.
pub fn capture(base: &Path, det: &mut Detector, name: &str, count: usize) -> Result<Vec<PathBuf>> {
    let dir = base.join("faces").join(name);
    fs::create_dir_all(&dir)?;
    let camera = Camera::open()?;
    let listener = TcpListener::bind(("0.0.0.0", STREAM_PORT));
    let turns = AtomicU8::new(0); // the camera may be mounted upside down
    let frame = || {
        let img = Img::decode(&camera.next(0)?.1, Some(JpegScale::Half)).ok()?;
        img.rotate90(turns.load(Relaxed)).encode(65).ok()
    };
    stream::with_preview(listener, frame, || take_photos(&camera, &dir, det, count, &turns))
}

/// Clockwise quarter turns that make the face in `img` upright; None without a face.
fn upright(det: &mut Detector, img: &Img) -> Result<Option<u8>> {
    let angle = best_angle(det, &shrink(img, 640), SCORE_THR, 90)?;
    Ok(angle.map(|a| ((4 - a / 90) % 4) as u8)) // angles go the other way
}

/// Keeps `turns` up to date for the preview.
fn take_photos(
    camera: &Camera,
    dir: &Path,
    det: &mut Detector,
    count: usize,
    turns: &AtomicU8,
) -> Result<Vec<PathBuf>> {
    let (mut saved, mut seq) = (vec![], 0);
    let (_, jpeg) = camera.next(0).context("kameradan görüntü alınamadı")?;
    if let Some(t) = Img::decode(&jpeg, None).ok().and_then(|img| upright(det, &img).transpose()).transpose()? {
        turns.store(t, Relaxed);
    }
    for i in 1..=count {
        println!("{i}/{count}: kameraya bak, başını hafif çevir");
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(2) {
            seq = camera.next(seq).context("kameradan görüntü alınamadı")?.0;
        }
        let (n, jpeg) = camera.next(seq).context("kameradan görüntü alınamadı")?;
        seq = n;
        let Ok(mut img) = Img::decode(&jpeg, None) else { continue };
        if let Some(t) = upright(det, &img)? {
            turns.store(t, Relaxed);
            img = img.rotate90(t);
        }
        let path = dir.join(format!("{}.jpg", SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs()));
        fs::write(&path, img.encode(95)?)?;
        saved.push(path);
    }
    ensure!(!saved.is_empty(), "kameradan görüntü alınamadı");
    Ok(saved)
}

fn load_models(base: &Path) -> Result<Enroller> {
    Enroller::load(&crate::environment()?, base)
}

// ---------- operations ----------

pub fn list(base: &Path) -> Result<Value> {
    Ok(json!({"faces": FaceDb::open(base)?.detail()}))
}

pub fn status(base: &Path) -> Result<Value> {
    Ok(json!({
        "service_active": service_active(),
        "faces": FaceDb::open(base)?.names(),
        "ip": wifi::local_ip(),
        "version": version(),
    }))
}

pub fn enroll(base: &Path, name: &str) -> Result<String> {
    ensure!(valid_name(name), "geçersiz isim");
    ensure!(!FaceDb::open(base)?.contains(name), "{name} zaten kayitli");
    let mut models = load_models(base)?;
    backup(base)?;
    while_stopped(|| {
        let mut db = FaceDb::open(base)?;
        let taken = capture(base, &mut models.detector, name, 8)?;
        let vectors = models.embed_folder(&db.photo_dir(name))?;
        if vectors.is_empty() {
            for photo in taken {
                fs::remove_file(photo)?;
            }
            let _ = fs::remove_dir(db.photo_dir(name)); // only if now empty
            bail!("fotograflarda yuz bulunamadi");
        }
        db.set(name, vectors)
    })
    .context("kayit basarisiz")?;
    let voice = tts::synth_name(base, name).unwrap_or_else(|e| format!("ses olusturulamadi: {e}"));
    Ok(format!("{name} kaydedildi ({voice})"))
}

pub fn add_photo(base: &Path, name: &str) -> Result<String> {
    ensure!(valid_name(name) && FaceDb::open(base)?.contains(name), "{name} bulunamadi");
    let mut models = load_models(base)?;
    backup(base)?;
    let n = while_stopped(|| {
        for photo in capture(base, &mut models.detector, name, 1)? {
            if models.embed_photo(&Img::decode(&fs::read(&photo)?, None)?)?.is_none() {
                fs::remove_file(photo)?;
                bail!("yuz bulunamadi, tekrar deneyin");
            }
        }
        rebuild_person(base, &mut models, name)
    })
    .context("fotograf eklenemedi")?;
    Ok(format!("{name} icin fotograf eklendi ({n} fotograf)"))
}

/// Recomputes one person's embeddings from their photos; nobody left in the photos = forgotten.
pub fn rebuild_person(base: &Path, models: &mut Enroller, name: &str) -> Result<usize> {
    let vectors = models.embed_folder(&base.join("faces").join(name))?;
    let n = vectors.len();
    FaceDb::open(base)?.set(name, vectors)?;
    Ok(n)
}

pub fn rebuild_after_delete(base: &Path, name: &str) -> Result<usize> {
    rebuild_person(base, &mut load_models(base)?, name)
}

pub fn rename(base: &Path, old: &str, new: &str) -> Result<String> {
    ensure!(valid_name(old) && valid_name(new), "geçersiz isim");
    backup(base)?;
    let ok = while_stopped(|| FaceDb::open(base)?.rename(old, new)).context("degistirme basarisiz")?;
    ensure!(ok, "isim degistirilemedi");
    let _ = tts::synth_name(base, new); // offline: the old recording stays until VOICE is used
    Ok(format!("{old} -> {new}"))
}

pub fn delete(base: &Path, name: &str) -> Result<String> {
    ensure!(valid_name(name), "geçersiz isim");
    backup(base)?;
    let ok = while_stopped(|| FaceDb::open(base)?.delete(name)).context("silme basarisiz")?;
    ensure!(ok, "{name} bulunamadi");
    Ok(format!("{name} silindi"))
}

/// The detector re-reads faces.json by itself; this restarts it for a clean state.
pub fn retrain(base: &Path) -> Result<String> {
    backup(base)?;
    while_stopped(|| FaceDb::open(base).map(drop)).context("yukleme basarisiz")?;
    Ok("bellek yuklendi".into())
}

/// Command line: optionally photograph `name`, then rebuild everyone from faces/.
pub fn enroll_cli(base: &Path, name: Option<&str>) -> Result<()> {
    let mut models = load_models(base)?;
    if let Some(name) = name {
        ensure!(valid_name(name), "geçersiz isim");
        capture(base, &mut models.detector, name, 8)?;
    }
    let mut db = FaceDb::open(base)?;
    let mut all = vec![];
    for entry in fs::read_dir(base.join("faces"))?.flatten() {
        if let (true, Ok(person)) = (entry.path().is_dir(), entry.file_name().into_string()) {
            println!("{person}: {} fotoğraf", photos(&entry.path()).len());
            all.push((person, models.embed_folder(&entry.path())?));
        }
    }
    db.clear();
    for (person, vectors) in all {
        println!("{person}: {} yüz", vectors.len());
        db.set(&person, vectors)?;
    }
    db.save()
}
