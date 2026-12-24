//! Joins the prepared WAV files into one sentence and plays it with aplay.
use crate::config::{SPEAK_GAP, WAKE_LEAD, WORD_GAP};
use anyhow::{Result, ensure};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::time::Instant;

/// Trims silence around each clip and joins them; every clip is resampled to the first one's rate.
pub fn join(clips: &[(u32, Vec<i16>)], lead: f64) -> Vec<i16> {
    let Some(&(rate, _)) = clips.first() else { return vec![] };
    let secs = |s: f64| (rate as f64 * s) as usize;
    // Pure zeros do not wake some sound cards, so the lead-in is very faint noise.
    let mut seed = 1u32;
    let mut out: Vec<i16> = (0..secs(lead))
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) as i16 % 21
        })
        .collect();
    for (i, (r, samples)) in clips.iter().enumerate() {
        if i > 0 {
            out.resize(out.len() + secs(WORD_GAP), 0);
        }
        let resampled;
        let a = if *r == rate {
            samples
        } else {
            resampled = resample(samples, *r, rate);
            &resampled
        };
        let loud = |s: &i16| s.unsigned_abs() > 150;
        let (from, to) = match (a.iter().position(loud), a.iter().rposition(loud)) {
            (Some(first), Some(last)) => {
                let pad = secs(0.04);
                (first.saturating_sub(pad), (last + pad).min(a.len()))
            }
            _ => (0, a.len()),
        };
        out.extend_from_slice(&a[from..to]);
    }
    out.resize(out.len() + secs(0.2), 0);
    out
}

fn resample(a: &[i16], from: u32, to: u32) -> Vec<i16> {
    let n = (a.len() as u64 * to as u64 / from as u64) as usize;
    let step = a.len().saturating_sub(1) as f64 / n.saturating_sub(1).max(1) as f64;
    (0..n)
        .map(|i| {
            let x = i as f64 * step;
            let j = (x as usize).min(a.len() - 1);
            let next = a[(j + 1).min(a.len() - 1)] as f64;
            (a[j] as f64 + (next - a[j] as f64) * x.fract()) as i16
        })
        .collect()
}

pub fn read_wav(path: &Path) -> Result<(u32, Vec<i16>)> {
    let mut r = hound::WavReader::open(path)?;
    let spec = r.spec();
    ensure!(spec.bits_per_sample == 16 && spec.channels == 1, "{} 16 bit mono olmalı", path.display());
    Ok((spec.sample_rate, r.samples::<i16>().collect::<Result<_, _>>()?))
}

pub fn write_wav(path: &Path, rate: u32, samples: &[i16]) -> Result<()> {
    let spec =
        hound::WavSpec { channels: 1, sample_rate: rate, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut w = hound::WavWriter::create(path, spec)?;
    for s in samples {
        w.write_sample(*s)?;
    }
    Ok(w.finalize()?)
}

pub struct Speaker {
    sounds: PathBuf,
    playing: Option<Child>,
    last: Option<Instant>,
    warned: bool,
}

impl Speaker {
    pub fn new(base: &Path) -> Self {
        Speaker { sounds: base.join("sounds"), playing: None, last: None, warned: false }
    }

    pub fn has(&self, key: &str) -> bool {
        self.sounds.join(format!("{key}.wav")).exists()
    }

    fn start(&self, keys: &[String]) -> Result<Child> {
        let clips = keys.iter().map(|k| read_wav(&self.sounds.join(format!("{k}.wav")))).collect::<Result<Vec<_>>>()?;
        let out = std::env::temp_dir().join("emo_say.wav");
        write_wav(&out, clips[0].0, &join(&clips, WAKE_LEAD))?;
        Ok(Command::new("aplay").arg("-q").arg(out).spawn()?)
    }

    /// Returns false when it is still talking, too soon, or a sound is missing.
    pub fn speak(&mut self, keys: &[String]) -> bool {
        let busy = self.playing.as_mut().is_some_and(|c| matches!(c.try_wait(), Ok(None)));
        if busy || self.last.is_some_and(|t| t.elapsed().as_secs_f64() < SPEAK_GAP) {
            return false;
        }
        match self.start(keys) {
            Ok(child) => {
                self.playing = Some(child);
                self.last = Some(Instant::now());
                true
            }
            Err(e) => {
                if !std::mem::replace(&mut self.warned, true) {
                    println!("UYARI: ses çalınamadı {keys:?}: {e}. Wi-Fi ile `emo gen-voices` çalıştırın.");
                }
                false
            }
        }
    }

    /// Startup/shutdown message; waits until it has been played.
    pub fn say_blocking(&self, key: &str) {
        if self.has(key)
            && let Ok(mut child) = self.start(&[key.into()])
        {
            let t = Instant::now();
            while t.elapsed().as_secs() < 8 && matches!(child.try_wait(), Ok(None)) {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}
