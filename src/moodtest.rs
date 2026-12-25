//! Measures how often the mood is right: a person makes a known expression and the app asks for a
//! reading. Only the results are stored (mood-tests.csv), never pictures.
use crate::config::{MIN_CONF, STREAM_PORT};
use crate::store::{stream_key, valid_name};
use crate::tracker::{EMOTIONS, Probs, top};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::time::{Duration, Instant};

const FILE: &str = "mood-tests.csv";
/// Scans averaged per reading.
const SCANS: usize = 4;

/// The newest scan of the running detector: its number and the mood of the largest face.
fn newest_scan(key: &str) -> Result<(u64, Option<Probs>)> {
    let mut s = TcpStream::connect(("127.0.0.1", STREAM_PORT)).context("algılayıcı çalışmıyor")?;
    s.set_read_timeout(Some(Duration::from_secs(5)))?;
    write!(s, "GET /mood HTTP/1.1\r\nX-Key: {key}\r\n\r\n")?;
    let mut reply = String::new();
    s.read_to_string(&mut reply)?;
    let body = reply.split_once("\r\n\r\n").context("algılayıcı yanıt vermedi")?.1;
    let v: Value = serde_json::from_str(body)?;
    Ok((v["scan"].as_u64().context("algılayıcı hazır değil")?, serde_json::from_value(v["probs"].clone())?))
}

/// Reads the mood of whoever is in front of the camera and stores it next to the `expected` one.
pub fn measure(base: &Path, expected: &str, person: &str) -> Result<Value> {
    ensure!(EMOTIONS.contains(&expected), "bilinmeyen duygu: {expected}");
    ensure!(valid_name(person), "geçersiz isim");
    let key = stream_key(base)?;
    let start = Instant::now();
    // The scan that is running now may still show the previous expression.
    let mut last = newest_scan(&key)?.0 + 1;
    let (mut sum, mut n) = ([0.0; 7], 0);
    while n < SCANS {
        ensure!(start.elapsed() < Duration::from_secs(12), "yüz görülemedi");
        std::thread::sleep(Duration::from_millis(100));
        let (scan, probs) = newest_scan(&key)?;
        if scan <= last {
            continue;
        }
        last = scan;
        if let Some(p) = probs {
            sum.iter_mut().zip(p).for_each(|(s, v)| *s += v / SCANS as f64);
            n += 1;
        }
    }
    let t = top(&sum);
    let time = chrono::Local::now().format("%Y-%m-%d %H:%M:%S");
    let mut f = fs::OpenOptions::new().create(true).append(true).open(base.join(FILE))?;
    if f.metadata()?.len() == 0 {
        writeln!(f, "time,person,expected,measured,confidence")?;
    }
    writeln!(f, "{time},{person},{expected},{},{:.1}", EMOTIONS[t], sum[t])?;
    Ok(json!({"measured": EMOTIONS[t], "confidence": sum[t].round(), "right": EMOTIONS[t] == expected}))
}

/// Counts over all readings. `said` tells what was measured for each expected mood. `sure` only
/// counts readings that the glasses would have spoken.
pub fn results(base: &Path) -> Result<Value> {
    let text = fs::read_to_string(base.join(FILE)).unwrap_or_default();
    let mut said: BTreeMap<&str, BTreeMap<&str, u32>> = BTreeMap::new();
    let mut people = BTreeSet::new();
    let (mut tests, mut right, mut sure, mut sure_right) = (0, 0, 0, 0);
    for line in text.lines().skip(1) {
        let [_, person, expected, measured, confidence] = line.split(',').collect::<Vec<_>>()[..] else {
            bail!("{FILE} bozuk: {line}");
        };
        let ok = (expected == measured) as u32;
        tests += 1;
        right += ok;
        if confidence.parse::<f64>()? >= MIN_CONF {
            sure += 1;
            sure_right += ok;
        }
        people.insert(person);
        *said.entry(expected).or_default().entry(measured).or_default() += 1;
    }
    Ok(json!({"tests": tests, "right": right, "people": people.len(), "said": said,
        "sure": sure, "sure_right": sure_right, "limit": MIN_CONF}))
}

pub fn clear(base: &Path) -> Result<String> {
    if base.join(FILE).exists() {
        fs::remove_file(base.join(FILE))?;
    }
    Ok("silindi".into())
}
