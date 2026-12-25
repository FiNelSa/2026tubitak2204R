//! Turkish voice files from Microsoft's online Edge voices.
//!
//! The service is unofficial. If the built-in client stops working, the `edge-tts` tool is
//! tried next (when installed); `EMO_TTS=edge-tts` makes it the first choice.
use crate::audio::write_wav;
use crate::config::{TTS_RATE, TTS_VOICE, VOICE_LEAD_SILENCE, VOICE_VOLUME};
use anyhow::{Context, Result, ensure};
use msedge_tts::tts::{SpeechConfig, client::connect};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
use std::process::Command;
use std::time::Duration;

/// Change the text here if a word is pronounced badly.
pub const PHRASES: [(&str, &str); 18] = [
    ("happy", "mutlu"),
    ("sad", "üzgün"),
    ("angry", "kızgın"),
    ("surprise", "şaşkın"),
    ("fear", "korkmuş"),
    ("disgust", "tiksinmiş"),
    ("neutral", "normal"),
    ("hazir", "Hazır"),
    ("kapaniyor", "Kapanıyor"),
    ("bilinmiyor", "Bilinmiyor"),
    ("biri", "Biri"),
    ("geliyor", "geliyor"),
    ("sign_waving", "el sallıyor"),
    ("sign_ok", "tamam diyor"),
    ("sign_chin", "düşünüyor"),
    ("sign_mouth", "ağzını kapatıyor"),
    ("sign_face", "yüzünü kapatıyor"),
    ("sign_lips", "sus diyor"),
];

fn require_online() -> Result<()> {
    let addr = "speech.platform.bing.com:443".to_socket_addrs().ok().and_then(|mut a| a.next());
    let ok = addr.is_some_and(|a| TcpStream::connect_timeout(&a, Duration::from_secs(5)).is_ok());
    ensure!(ok, "Wi-Fi baglantisi gerekli: ses uretimi icin internete ulasilamiyor");
    Ok(())
}

fn builtin(text: &str) -> Result<Vec<u8>> {
    let config = SpeechConfig {
        voice_name: format!("Microsoft Server Speech Text to Speech Voice (tr-TR, {TTS_VOICE})"),
        audio_format: "audio-24khz-48kbitrate-mono-mp3".into(),
        pitch: 0,
        rate: TTS_RATE,
        volume: 0,
    };
    let text = text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
    Ok(connect()?.synthesize(&text, &config)?.audio_bytes)
}

fn edge_tts(text: &str) -> Result<Vec<u8>> {
    let venv = Path::new(&std::env::var("HOME").unwrap_or_default()).join("emo/bin/edge-tts");
    let program = if venv.exists() { venv } else { "edge-tts".into() };
    let out = std::env::temp_dir().join(format!("emo-tts-{}.mp3", std::process::id()));
    let r = Command::new(program)
        .args(["--voice", &format!("tr-TR-{TTS_VOICE}"), &format!("--rate={TTS_RATE:+}%"), &format!("--text={text}")])
        .arg("--write-media")
        .arg(&out)
        .output()
        .context("edge-tts kurulu değil")?;
    let mp3 = std::fs::read(&out);
    let _ = std::fs::remove_file(out);
    ensure!(r.status.success(), "edge-tts: {}", String::from_utf8_lossy(&r.stderr));
    Ok(mp3?)
}

/// Lowers the volume for in-ear use and adds silence so a waking sound card swallows nothing.
pub fn post_process(rate: u32, samples: &[i16]) -> Vec<i16> {
    let mut out = vec![0; (rate as f64 * VOICE_LEAD_SILENCE) as usize];
    out.extend(samples.iter().map(|s| (*s as f32 * VOICE_VOLUME) as i16));
    out
}

fn synth(text: &str, path: &Path) -> Result<()> {
    let first_edge = std::env::var("EMO_TTS").is_ok_and(|v| v == "edge-tts");
    let (a, b): (fn(&str) -> Result<Vec<u8>>, fn(&str) -> Result<Vec<u8>>) =
        if first_edge { (edge_tts, builtin) } else { (builtin, edge_tts) };
    let mp3 = a(text).or_else(|e| {
        println!("ses motoru hatası: {e:#}; yedek deneniyor");
        b(text).map_err(|_| e)
    })?;
    let audio = nanomp3::decode_all::<i16>(&mp3);
    ensure!(!audio.samples.is_empty(), "ses servisi boş yanıt verdi");
    // The detector may be looking for this file: it must never see half of it.
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    write_wav(&tmp, audio.sample_rate, &post_process(audio.sample_rate, &audio.samples))?;
    Ok(std::fs::rename(tmp, path)?)
}

/// Writes sounds/name_<name>.wav and returns the message shown in the phone app.
pub fn synth_name(base: &Path, name: &str) -> Result<String> {
    require_online()?;
    let dir = base.join("sounds");
    std::fs::create_dir_all(&dir)?;
    synth(name, &dir.join(format!("name_{name}.wav")))?;
    Ok(format!("voice ready -> sounds/name_{name}.wav"))
}

/// Creates the phrases that an update added. Without Wi-Fi it tries again every minute.
pub fn add_missing(base: &Path) {
    let dir = base.join("sounds");
    let _ = std::fs::create_dir_all(&dir);
    for (key, text) in PHRASES {
        let path = dir.join(format!("{key}.wav"));
        while !path.exists() {
            match require_online().and_then(|_| synth(text, &path)) {
                Ok(()) => println!("Yeni ses: {text}"),
                Err(_) => std::thread::sleep(Duration::from_secs(60)),
            }
        }
    }
}

/// Creates every phrase plus the name of each person in faces/.
pub fn generate_all(base: &Path) -> Result<()> {
    require_online()?;
    let dir = base.join("sounds");
    std::fs::create_dir_all(&dir)?;
    for (key, text) in PHRASES {
        synth(text, &dir.join(format!("{key}.wav"))).with_context(|| key.to_string())?;
        println!("ok: {key} -> {text}");
    }
    for entry in std::fs::read_dir(base.join("faces")).into_iter().flatten().flatten() {
        if let Some(name) = entry.file_name().to_str().filter(|_| entry.path().is_dir()) {
            println!("ok: {}", synth_name(base, name)?);
        }
    }
    Ok(())
}
