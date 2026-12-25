//! Bluetooth (RFCOMM) server for the phone app: one text command per line, one `OK`/`ERR` line back.
use crate::distance::{read_max_distance, write_max_distance};
use crate::store::valid_name;
use crate::{mgmt, moodtest, tts, wifi};
use anyhow::{Context, Result, bail, ensure};
use bluer::rfcomm::{Profile, Role, Stream};
use futures::StreamExt;
use std::path::Path;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// The phone app looks the service up by this id.
const SERVICE: bluer::Uuid = bluer::Uuid::from_u128(0x944f5320_3b8a_11ee_be56_0242ac120002);
const CHANNEL: u16 = 22;
const MAX_LINE: usize = 64 * 1024;

pub fn handle(base: &Path, line: &str) -> String {
    match run(base, line) {
        Ok(s) if s.is_empty() => "OK".into(),
        Ok(s) => format!("OK {s}"),
        Err(e) => format!("ERR {e:#}"),
    }
    .replace(['\r', '\n'], " ")
}

fn run(base: &Path, line: &str) -> Result<String> {
    let line = line.trim();
    let (cmd, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    let cmd = cmd.to_uppercase();
    let args: Vec<&str> = rest.split_whitespace().collect();
    let name = || -> Result<&str> {
        let n = args.first().with_context(|| format!("kullanim: {cmd} <isim>"))?;
        ensure!(valid_name(n), "geçersiz isim");
        Ok(n)
    };
    match cmd.as_str() {
        "" => bail!("bos komut"),
        "LIST" => Ok(mgmt::list(base)?.to_string()),
        "STATUS" => Ok(mgmt::status(base)?.to_string()),
        "ENROLL" => mgmt::enroll(base, name()?),
        "RENAME" => match args[..] {
            [old, new, ..] => mgmt::rename(base, old, new),
            _ => bail!("kullanim: RENAME <eski> <yeni>"),
        },
        "DELETE" => mgmt::delete(base, name()?),
        "FORGET" => mgmt::forget(base, name()?),
        "DELETED" => Ok(mgmt::deleted_people(base)?.to_string()),
        "FORGET_DELETED" => mgmt::forget_deleted(base),
        "MOOD_TEST" => match args[..] {
            [mood, person] => Ok(moodtest::measure(base, mood, person)?.to_string()),
            _ => bail!("kullanim: MOOD_TEST <duygu> <isim>"),
        },
        "MOOD_RESULTS" => Ok(moodtest::results(base)?.to_string()),
        "MOOD_CLEAR" => moodtest::clear(base),
        "ADD_PHOTO" => mgmt::add_photo(base, name()?),
        "VOICE" => tts::synth_name(base, name()?).context("ses olusturulamadi"),
        "RETRAIN" => mgmt::retrain(base),
        "RESTART" => mgmt::restart(),
        // session() does the actual work after answering.
        "SHUTDOWN" => mgmt::shutdown(),
        "UPDATE" => mgmt::update(),
        "DISTANCE" => Ok(format!("{:?}", read_max_distance(base))),
        "SETDISTANCE" => {
            let value = args.first().context("kullanim: SETDISTANCE <metre>")?;
            Ok(format!("{:?}", write_max_distance(base, value)?))
        }
        "BACKUPS" => Ok(serde_json::to_string(&mgmt::backups(base))?),
        "ROLLBACK" => mgmt::rollback(base, args.first().copied()),
        "WIFI_LIST" => Ok(wifi::scan()?.to_string()),
        "WIFI_CONNECT" => {
            let v: serde_json::Value = serde_json::from_str(rest)?;
            wifi::connect(v["ssid"].as_str().unwrap_or(""), v["password"].as_str().unwrap_or(""))
        }
        _ => bail!("bilinmeyen komut: {cmd}"),
    }
}

async fn session(base: &Path, stream: &mut Stream) -> Result<()> {
    let (mut buf, mut chunk) = (Vec::new(), [0; 1024]);
    loop {
        let n = stream.read(&mut chunk).await?;
        if n == 0 {
            return Ok(());
        }
        buf.extend_from_slice(&chunk[..n]);
        ensure!(buf.len() <= MAX_LINE, "satır çok uzun");
        while let Some(end) = buf.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = buf.drain(..=end).collect();
            let line = String::from_utf8_lossy(&line).trim().to_string();
            let Some(cmd) = line.split_whitespace().next() else { continue };
            println!("<- {cmd}"); // arguments may hold a password
            if cmd.eq_ignore_ascii_case("QUIT") {
                stream.write_all(b"BYE\n").await?;
                return Ok(());
            }
            let cmd = cmd.to_string();
            let base = base.to_path_buf();
            let reply = tokio::task::spawn_blocking(move || handle(&base, &line)).await?;
            // STATUS contains the camera key, which does not belong in the log.
            println!("-> {}", if cmd.eq_ignore_ascii_case("STATUS") { "(STATUS)" } else { &reply });
            stream.write_all(format!("{reply}\n").as_bytes()).await?;
            if let Some(work) = mgmt::Afterwards::for_reply(&cmd, &reply) {
                stream.flush().await?;
                tokio::time::sleep(Duration::from_secs(1)).await; // let the answer reach the phone
                if let Err(e) = tokio::task::spawn_blocking(move || work.start()).await? {
                    println!("{e:#}");
                }
            }
        }
    }
}

#[tokio::main(flavor = "current_thread")]
pub async fn serve(base: &Path) -> Result<()> {
    let bluetooth = bluer::Session::new().await?;
    let adapter = bluetooth.default_adapter().await.context("Bluetooth adaptörü yok")?;
    adapter.set_powered(true).await?;
    adapter.set_discoverable_timeout(0).await?;
    adapter.set_discoverable(true).await?;
    adapter.set_pairable(true).await?;
    let mut clients = bluetooth
        .register_profile(Profile {
            uuid: SERVICE,
            name: Some("Sosyal Gözlük".into()),
            role: Some(Role::Server),
            channel: Some(CHANNEL),
            require_authentication: Some(true),
            require_authorization: Some(false),
            ..Default::default()
        })
        .await
        .context("Bluetooth servisi kaydedilemedi")?;
    println!("Sosyal Gözlük Bluetooth sunucu basladi, RFCOMM kanali {CHANNEL}");

    while let Some(request) = clients.next().await {
        println!("Baglanti: {}", request.device());
        let mut stream = match request.accept() {
            Ok(s) => s,
            Err(e) => {
                println!("Baglanti hatasi: {e}");
                continue;
            }
        };
        // Only needed for pairing, so hide while a phone is connected.
        let _ = adapter.set_discoverable(false).await;
        if let Err(e) = session(base, &mut stream).await {
            println!("Baglanti hatasi: {e}");
        }
        drop(stream);
        let _ = adapter.set_discoverable(true).await;
        println!("Baglanti kapatildi, yeni baglanti bekleniyor...");
    }
    bail!("Bluetooth servisi kapandı")
}
