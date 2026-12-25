//! Tunable settings.
pub const CAMERA: &str = "/dev/video0";
pub const CAM_SIZE: (u32, u32) = (1920, 1080);
/// Seconds between scans. With one face a scan takes about 0.5 s on a Pi 4.
pub const PERIOD: f64 = 0.6;
pub const DETECT_W: usize = 960;
pub const SCORE_THR: f32 = 0.7;
pub const ENROLL_SCORE_THR: f32 = 0.8;
pub const EMA_ALPHA: f64 = 0.5;
/// Smoothed emotions below this percentage are not announced: silence is better than a guess.
pub const MIN_CONF: f64 = 50.0;
/// Consecutive scans needed to confirm an emotion or a name.
pub const CONFIRM_N: u32 = 2;
/// Scans after which a person is announced without a mood when the mood stays unsure.
pub const UNSURE_N: u32 = 4;
pub const CLEAR_AFTER: f64 = 8.0;
/// Seconds of faint noise that wake the sound card. Raise it if first letters are swallowed.
pub const WAKE_LEAD: f64 = 0.8;
pub const WORD_GAP: f64 = 0.15;
pub const SPEAK_GAP: f64 = 2.5;
/// distance = FOCAL_PX * FACE_WIDTH_M / face width in the DETECT_W frame. Recalibrate for a new camera.
pub const FACE_WIDTH_M: f64 = 0.16;
pub const FOCAL_PX: f64 = 800.0;
pub const FACE_PAD: f64 = 0.12;
/// "Semih geliyor": who comes at least this many metres closer within a few scans ...
pub const COMING_DROP: f64 = 0.5;
/// ... and starts at least this many metres away. Closer than that, somebody is already here.
pub const COMING_FROM: f64 = 1.5;
/// A hand sign is said again only after this many seconds without it.
pub const SIGN_AGAIN: f64 = 5.0;
/// Seconds that a sign waits for its turn to be spoken. A wave is often over before the last sentence is.
pub const SIGN_WAIT: f64 = 2.0;
/// Cosine similarity, OpenCV's reference value for SFace.
pub const MATCH_THR: f32 = 0.363;
/// Backups kept; every change to the known faces makes one.
pub const BACKUPS: usize = 10;
pub const STREAM_PORT: u16 = 8080;
pub const STREAM_DETECT_W: usize = 640;
pub const TTS_VOICE: &str = "EmelNeural";
pub const TTS_RATE: i32 = -20;
pub const VOICE_VOLUME: f32 = 0.6;
pub const VOICE_LEAD_SILENCE: f64 = 0.4;
/// CPU threads per model. On a Pi 4, 3 or 4 are barely faster and run much hotter.
/// While nobody is in view, faces are looked for with one.
pub const THREADS: usize = 2;
