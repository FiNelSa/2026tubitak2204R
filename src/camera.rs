//! Camera thread: keeps only the newest JPEG, so readers never see a stale frame.
use crate::config::{CAM_SIZE, CAMERA};
use anyhow::{Context, Result};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

#[derive(Default)]
struct Shared {
    frame: Mutex<(u64, Arc<Vec<u8>>)>,
    ready: Condvar,
    stop: AtomicBool,
}

pub struct Camera {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

fn open() -> Result<rscam::Camera> {
    let mut cam = rscam::Camera::new(CAMERA)?;
    cam.start(&rscam::Config {
        interval: (1, 30),
        resolution: CAM_SIZE,
        format: b"MJPG",
        nbuffers: 3,
        ..Default::default()
    })?;
    Ok(cam)
}

impl Camera {
    pub fn open() -> Result<Self> {
        let shared = Arc::new(Shared::default());
        let (tx, rx) = mpsc::channel();
        let s = shared.clone();
        let thread = std::thread::spawn(move || {
            let cam = match open() {
                Ok(c) => c,
                Err(e) => return drop(tx.send(Err(e))),
            };
            let _ = tx.send(Ok(()));
            while !s.stop.load(Relaxed) {
                match cam.capture() {
                    Ok(f) => {
                        let mut slot = s.frame.lock().unwrap();
                        *slot = (slot.0 + 1, Arc::new(f.to_vec()));
                        s.ready.notify_all();
                    }
                    Err(e) => {
                        // Unplugged: systemd restarts the service until the camera is back.
                        println!("Kamera koptu: {e}");
                        std::process::exit(1);
                    }
                }
            }
        });
        rx.recv()?.with_context(|| format!("kamera açılamadı ({CAMERA})"))?;
        Ok(Camera { shared, thread: Some(thread) })
    }

    /// Waits up to 3 s for a frame newer than `after`; returns its number and JPEG bytes.
    pub fn next(&self, after: u64) -> Option<(u64, Arc<Vec<u8>>)> {
        let slot = self.shared.frame.lock().unwrap();
        let (slot, timeout) =
            self.shared.ready.wait_timeout_while(slot, Duration::from_secs(3), |s| s.0 <= after).unwrap();
        (!timeout.timed_out()).then(|| slot.clone())
    }
}

impl Drop for Camera {
    fn drop(&mut self) {
        self.shared.stop.store(true, Relaxed);
        if let Some(t) = self.thread.take() {
            // A frozen camera never returns from capture(); do not hang with it.
            for _ in 0..50 {
                if t.is_finished() {
                    let _ = t.join();
                    return;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }
}
