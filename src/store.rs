//! Known faces: faces.json (name -> embeddings) plus faces/<name>/ and sounds/name_<name>.wav.
use crate::config::MATCH_THR;
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Same rule as the phone app: letters, digits, `_` and `-`.
pub fn valid_name(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '-')
}

/// True when `s` names something directly inside a folder (no way to climb out).
pub fn safe_component(s: &str) -> bool {
    !s.is_empty() && s != "." && s != ".." && !s.contains(['/', '\\', '\0'])
}

type Stamp = Option<(SystemTime, u64)>;

pub struct FaceDb {
    base: PathBuf,
    faces: BTreeMap<String, Vec<Vec<f32>>>,
    stamp: Stamp,
}

impl FaceDb {
    pub fn open(base: &Path) -> Result<Self> {
        let mut db = FaceDb { base: base.into(), faces: BTreeMap::new(), stamp: None };
        db.stamp = db.current_stamp();
        db.faces = db.read()?;
        Ok(db)
    }

    fn path(&self) -> PathBuf {
        self.base.join("faces.json")
    }

    fn read(&self) -> Result<BTreeMap<String, Vec<Vec<f32>>>> {
        match fs::read(self.path()) {
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(BTreeMap::new()),
            r => Ok(serde_json::from_slice(&r?)?),
        }
    }

    fn current_stamp(&self) -> Stamp {
        let m = fs::metadata(self.path()).ok()?;
        Some((m.modified().ok()?, m.len()))
    }

    /// Picks up changes written by the other process; keeps the old faces if the file is unreadable.
    pub fn reload_if_changed(&mut self) {
        let stamp = self.current_stamp();
        if stamp != self.stamp
            && let Ok(faces) = self.read()
        {
            self.faces = faces;
            self.stamp = stamp;
            println!("faces.json yenilendi: {:?}", self.names());
        }
    }

    pub fn save(&mut self) -> Result<()> {
        let tmp = self.base.join("faces.tmp");
        let mut f = fs::File::create(&tmp)?;
        f.write_all(&serde_json::to_vec(&self.faces)?)?;
        f.sync_all()?; // the glasses can lose power at any moment
        fs::rename(tmp, self.path())?;
        self.stamp = self.current_stamp();
        Ok(())
    }

    pub fn names(&self) -> Vec<&str> {
        self.faces.keys().map(String::as_str).collect()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.faces.contains_key(name)
    }

    pub fn identify(&mut self, v: &[f32]) -> Option<String> {
        self.reload_if_changed();
        let mut best = (None, MATCH_THR);
        for (name, vectors) in &self.faces {
            for known in vectors {
                let score = known.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
                if score >= best.1 {
                    best = (Some(name), score);
                }
            }
        }
        best.0.cloned()
    }

    /// Replaces a person's embeddings; an empty list forgets the person.
    pub fn set(&mut self, name: &str, vectors: Vec<Vec<f32>>) -> Result<()> {
        if vectors.is_empty() {
            self.faces.remove(name);
        } else {
            self.faces.insert(name.into(), vectors);
        }
        self.save()
    }

    pub fn clear(&mut self) {
        self.faces.clear();
    }

    pub fn photo_dir(&self, name: &str) -> PathBuf {
        self.base.join("faces").join(name)
    }

    fn voice(&self, name: &str) -> PathBuf {
        self.base.join("sounds").join(format!("name_{name}.wav"))
    }

    pub fn detail(&self) -> Value {
        self.faces
            .iter()
            .map(|(name, v)| json!({"name": name, "photos": v.len(), "has_voice": self.voice(name).exists()}))
            .collect()
    }

    pub fn delete(&mut self, name: &str) -> Result<bool> {
        ensure!(safe_component(name), "geçersiz isim");
        let removed = self.faces.remove(name).is_some();
        if removed {
            self.save()?;
        }
        for r in [fs::remove_dir_all(self.photo_dir(name)), fs::remove_file(self.voice(name))] {
            if let Err(e) = r
                && e.kind() != ErrorKind::NotFound
            {
                return Err(e.into());
            }
        }
        Ok(removed)
    }

    pub fn rename(&mut self, old: &str, new: &str) -> Result<bool> {
        ensure!(safe_component(old) && valid_name(new), "geçersiz isim");
        if !self.contains(old) || (old != new && self.contains(new)) {
            return Ok(false);
        }
        if old == new {
            return Ok(true);
        }
        for (from, to) in [(self.photo_dir(old), self.photo_dir(new)), (self.voice(old), self.voice(new))] {
            if from.exists() {
                fs::rename(from, to)?;
            }
        }
        let vectors = self.faces.remove(old).unwrap_or_default();
        self.faces.insert(new.into(), vectors);
        self.save()?;
        Ok(true)
    }
}
