//! Maximum scan distance, set from the phone (bt process) and read by the detector on every scan.
use anyhow::{Result, anyhow, ensure};
use std::fs;
use std::path::Path;

const DEFAULT: f64 = 3.0;
const RANGE: std::ops::RangeInclusive<f64> = 0.5..=10.0;

pub fn read_max_distance(base: &Path) -> f64 {
    fs::read_to_string(base.join("distance.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v["max_distance_m"].as_f64())
        .filter(|v| RANGE.contains(v))
        .unwrap_or(DEFAULT)
}

pub fn write_max_distance(base: &Path, value: &str) -> Result<f64> {
    let v: f64 = value.parse().map_err(|_| anyhow!("mesafe sayı olmalı"))?;
    ensure!(RANGE.contains(&v), "mesafe 0.5-10.0 m arasında olmalı");
    let tmp = base.join("distance.json.tmp");
    fs::write(&tmp, serde_json::json!({ "max_distance_m": v }).to_string())?;
    fs::rename(tmp, base.join("distance.json"))?;
    Ok(v)
}
