//! Face management used by the phone app. Everything that changes data makes a backup first.
use crate::camera::Camera;
use crate::config::{BACKUPS, SCORE_THR, STREAM_PORT};
use crate::img::Img;
use crate::models::{Detector, Enroller};
use crate::store::{FaceDb, safe_component, stream_key, valid_name};
use crate::vision::{best_angle, photos, shrink};
use crate::{stream, tts, wifi};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::net::TcpListener;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::Relaxed};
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
    drop_old_backups(base)?;
    Ok(name)
}

/// Every backup, oldest first.
pub fn backups(base: &Path) -> Vec<String> {
    let mut v: Vec<String> = fs::read_dir(base.join("backups"))
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    v.sort();
    v
}

/// Face photos are personal, so old backups do not pile up.
fn drop_old_backups(base: &Path) -> Result<()> {
    let all = backups(base);
    let ours: Vec<_> = all.iter().filter(|n| n.starts_with("faces-")).collect();
    for old in &ours[..ours.len().saturating_sub(BACKUPS)] {
        fs::remove_dir_all(base.join("backups").join(old))?;
    }
    Ok(())
}

// ---------- delete forever ----------

fn folder_names(dir: &Path) -> Vec<String> {
    let entries = fs::read_dir(dir).into_iter().flatten().flatten();
    entries.filter(|e| e.path().is_dir()).filter_map(|e| e.file_name().into_string().ok()).collect()
}

/// Removes everyone chosen by `gone` from every backup. With `dry_run` it only looks.
fn purge_backups(base: &Path, gone: impl Fn(&str) -> bool, dry_run: bool) -> Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    for backup in backups(base) {
        let dir = base.join("backups").join(backup);
        for name in folder_names(&dir.join("faces")).into_iter().filter(|n| gone(n)) {
            if !dry_run {
                fs::remove_dir_all(dir.join("faces").join(&name))?;
            }
            names.insert(name);
        }
        let file = dir.join("faces.json");
        if !file.exists() {
            continue;
        }
        let mut faces: serde_json::Map<String, Value> = serde_json::from_slice(&fs::read(&file)?)?;
        let before = faces.len();
        names.extend(faces.keys().filter(|n| gone(n)).cloned());
        faces.retain(|n, _| !gone(n));
        if faces.len() != before && !dry_run {
            let tmp = dir.join("faces.tmp");
            fs::write(&tmp, serde_json::to_vec(&faces)?)?;
            fs::rename(tmp, file)?;
        }
    }
    Ok(names)
}

/// People who are no longer known but still have photos or data in the backups.
pub fn deleted_people(base: &Path) -> Result<Value> {
    let db = FaceDb::open(base)?;
    Ok(json!({"names": purge_backups(base, |n| !db.contains(n), true)?}))
}

/// Deletes one person for good: photos, voice and every backup. Cannot be undone.
pub fn forget(base: &Path, name: &str) -> Result<String> {
    ensure!(valid_name(name), "geçersiz isim");
    while_stopped(|| FaceDb::open(base)?.delete(name)).context("silme basarisiz")?;
    purge_backups(base, |n| n == name, false)?;
    Ok(format!("{name} kalici olarak silindi"))
}

/// The same for everyone in `deleted_people`.
pub fn forget_deleted(base: &Path) -> Result<String> {
    let mut db = FaceDb::open(base)?;
    let known: Vec<String> = db.names().into_iter().map(Into::into).collect();
    let names = purge_backups(base, |n| !known.iter().any(|k| k == n), false)?;
    for name in &names {
        db.delete(name)?; // a voice file or photos may be left
    }
    Ok(names.into_iter().collect::<Vec<_>>().join(", "))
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

/// What the phone sees while photos are taken.
#[derive(Default)]
struct Progress {
    /// Quarter turns that make the preview upright; the camera may be mounted upside down.
    turns: AtomicU8,
    taken: AtomicUsize,
    /// The last try showed nobody, or more than one person.
    no_face: AtomicBool,
}

/// Takes `count` usable photos (exactly one face), at least two seconds apart, turned upright, into
/// faces/<name>/. Unusable ones are not kept but tried again, up to twice `count` tries in all.
/// Returns the embeddings of the kept photos. The phone can watch.
fn capture(base: &Path, models: &mut Enroller, name: &str, count: usize) -> Result<Vec<Vec<f32>>> {
    let dir = base.join("faces").join(name);
    fs::create_dir_all(&dir)?;
    let camera = Camera::open()?;
    let listener = TcpListener::bind(("0.0.0.0", STREAM_PORT));
    let progress = Progress::default();
    let frame = || {
        let img = Img::decode(&camera.next(0)?.1, Some(JpegScale::Half)).ok()?;
        let jpeg = img.rotate90(progress.turns.load(Relaxed)).encode(65).ok()?;
        let (taken, no_face) = (progress.taken.load(Relaxed), progress.no_face.load(Relaxed));
        Some((format!("X-Photos: {taken}/{count}\r\nX-No-Face: {}\r\n", no_face as u8), jpeg))
    };
    let result = stream::with_preview(listener, &stream_key(base)?, frame, || {
        take_photos(&camera, &dir, models, count, &progress)
    });
    let _ = fs::remove_dir(&dir); // only works if nothing was saved
    result
}

/// Clockwise quarter turns that make the face in `img` upright; None without a face.
fn upright(det: &mut Detector, img: &Img) -> Result<Option<u8>> {
    let angle = best_angle(det, &shrink(img, 640), SCORE_THR, 90)?;
    Ok(angle.map(|a| ((4 - a / 90) % 4) as u8)) // angles go the other way
}

fn take_photos(
    camera: &Camera,
    dir: &Path,
    models: &mut Enroller,
    count: usize,
    progress: &Progress,
) -> Result<Vec<Vec<f32>>> {
    let (mut vectors, mut seq) = (vec![], 0);
    let tries = (2 * count).max(5);
    for i in 0..=tries {
        // The first look only turns the preview; people need a moment to get ready.
        let start = Instant::now();
        while i > 0 && start.elapsed() < Duration::from_secs(2) {
            seq = camera.next(seq).context("kameradan görüntü alınamadı")?.0;
        }
        let (n, jpeg) = camera.next(seq).context("kameradan görüntü alınamadı")?;
        seq = n;
        let Ok(mut img) = Img::decode(&jpeg, None) else { continue };
        let turns = upright(&mut models.detector, &img)?;
        if let Some(t) = turns {
            progress.turns.store(t, Relaxed);
            img = img.rotate90(t);
        }
        if i == 0 {
            continue;
        }
        let vector = if turns.is_some() { models.embed_photo(&img)? } else { None };
        progress.no_face.store(vector.is_none(), Relaxed);
        let Some(vector) = vector else {
            println!("yüz görünmüyor ya da birden fazla kişi var, tekrar deneniyor");
            continue;
        };
        fs::write(
            dir.join(format!("{}.jpg", SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs())),
            img.encode(95)?,
        )?;
        vectors.push(vector);
        progress.taken.store(vectors.len(), Relaxed);
        println!("{}/{count}: başını hafif çevir", vectors.len());
        if vectors.len() == count {
            break;
        }
    }
    ensure!(!vectors.is_empty(), "yuz gorunmuyor ya da birden fazla kisi var");
    Ok(vectors)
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
        "key": stream_key(base)?,
    }))
}

/// Photos per new person.
const PHOTOS: usize = 8;

pub fn enroll(base: &Path, name: &str) -> Result<String> {
    ensure!(valid_name(name), "geçersiz isim");
    ensure!(!FaceDb::open(base)?.contains(name), "{name} zaten kayitli");
    let mut models = load_models(base)?;
    backup(base)?;
    let n = while_stopped(|| {
        let vectors = capture(base, &mut models, name, PHOTOS)?;
        let n = vectors.len();
        FaceDb::open(base)?.set(name, vectors)?;
        Ok(n)
    })
    .context("kayit basarisiz")?;
    let voice = tts::synth_name(base, name).unwrap_or_else(|e| format!("ses olusturulamadi: {e}"));
    Ok(format!("{name} kaydedildi, {n}/{PHOTOS} fotograf ({voice})"))
}

pub fn add_photo(base: &Path, name: &str) -> Result<String> {
    ensure!(valid_name(name) && FaceDb::open(base)?.contains(name), "{name} bulunamadi");
    let mut models = load_models(base)?;
    backup(base)?;
    let n = while_stopped(|| {
        let vectors = capture(base, &mut models, name, 1)?;
        FaceDb::open(base)?.add(name, vectors)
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
        capture(base, &mut models, name, PHOTOS)?;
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
