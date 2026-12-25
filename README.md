# Sosyal Gözlük (Raspberry Pi 4)

Finds faces with the camera, recognises people, and says in Turkish what their mood is and when somebody
is coming ("Semih geliyor"). The phone app is in [`android/`](android).

## Install or update

First time, on a Pi 4 with 64-bit Raspberry Pi OS Bookworm and the user `pi`:

```bash
curl -fsSL https://raw.githubusercontent.com/FiNelSa/2026tubitak2204R/main/update.sh | bash
```

After that:

```bash
bash ~/app-rust/bin/update.sh            # newest build of the main branch
bash ~/app-rust/bin/update.sh rollback   # back to the build before the last update
```

The phone app can also do this: **••• → Gözlüğü Güncelle** (the Pi must be on Wi-Fi). If a new build
does not run, the Pi goes back to the earlier one by itself.

The program is in `~/app-rust/bin`. Your data is in `~/app` (`faces.json`, `faces/`, `sounds/`,
`backups/`, `distance.json`) and is never replaced.

## Develop

From the PC, in this folder. The Pi builds the program, so the PC needs no Rust:

```bash
bash dev.sh install      # copy to the Pi, build, install, restart
```

To ship a change, push it to `main`. GitHub tests and builds it (`.github/workflows/build.yml`), and
`update.sh` installs it once the build is green. A failed build leaves the previous one in place.

On the Pi, from `~/app`: `~/app-rust/bin/emo` lists the commands. Logs: `journalctl -u emo -f`.

## Phone app

Kotlin, in `android/`. It talks to the Pi over Bluetooth and shows the camera and photos over Wi-Fi.
While the Pi photographs a person, the detector (and its camera page) is stopped, so the program
serves `/frame.jpg` itself until the photos are taken.

```bash
cd android && ./gradlew :app:testDebugUnitTest :app:assembleDebug
```

To release it, raise `versionCode` and `versionName` in `app/build.gradle.kts`, build the debug APK
**on the PC that built the earlier ones** (phones refuse an update signed with another key), and
attach it to a release:

- The tag must be `v<versionCode>`, for example `v6`; the app's updater ignores tags like `v1.0.0`.
- It must be the repo's *latest* release and contain the APK.

App 1.4 and older look for updates in the old repo (`2026tubitak2204`), so 1.5 must be released there
too.

## Code

| File | Job |
|---|---|
| `main.rs` | commands and the scan loop |
| `config.rs` | every setting |
| `camera.rs`, `img.rs` | newest camera frame; JPEG, resize, rotate |
| `models.rs`, `onnx_patch.rs` | YuNet, SFace and HSEmotion on ONNX Runtime |
| `vision.rs` | find faces at any rotation and turn them upright |
| `approach.rs` | noticing who is coming closer |
| `tracker.rs` | smoothing and deciding what to say |
| `audio.rs`, `tts.rs` | playing and creating voice files |
| `moodtest.rs` | measuring how often the mood is right |
| `store.rs`, `mgmt.rs` | known faces; add, rename, delete, backup; shutdown, update |
| `bt.rs`, `stream.rs`, `wifi.rs` | phone commands, camera stream and photos, Wi-Fi |

## Good to know

- The camera and photos on port 8080 need the key in `~/app/stream.key`. The app gets it over
  Bluetooth, so only paired phones can look. In a browser: `http://<pi-ip>:8080/?key=<key>`. The
  connection is not encrypted, so still use a Wi-Fi network you trust. App 1.5 and older do not know
  the key and show no camera.
- Every change to the known faces makes a backup; the newest 10 are kept. "Delete" keeps a person in
  those backups (so it can be undone), "Delete Forever" removes them there too.
- Works at any camera rotation. YuNet reports an upright-looking face even on an upside-down head, so
  the program compares its scores at 8 angles instead of trusting its landmarks. It remembers the
  camera's angle and, when nobody is found, tries one other angle per scan.
- Nearly all processor time goes to the neural networks, mostly to looking for faces while nobody is
  in view. That search runs on one thread, which costs a quarter less than two; as soon as somebody is
  there, two threads are used for speed.
- A face crop is shrunk to 320 px before its second detection. At full size YuNet missed 14 of 30
  close-up test faces; at 320 px it missed none.
- The stream is drawn only while someone watches.
- Enrolling keeps only photos with exactly one face and tries again for the others.
- A scan with one face takes about 0.5 s, and a mood needs two scans before it is spoken. Below 50%
  confidence no mood is spoken (`MIN_CONF`); after four such scans the glasses say only who is there.
- "Semih geliyor" is said once when somebody comes at least 0.5 m closer within a few scans, starting at
  least 1.5 m away (`COMING_DROP`, `COMING_FROM`). It comes before the mood. Whoever is still unknown
  after four scans is "Biri geliyor". It is said again only after the person was out of view for 8 s.
- The camera only sees that the distance shrinks. Walking up to somebody who stands still therefore also
  counts as coming.
- `emo replay <jpg>...` treats pictures as camera frames and prints what would be said.
- Unknown people are announced as "Bilinmiyor".
- Phrases without a recording in `sounds/`, for example after an update, are created as soon as there is
  Wi-Fi.

## How accurate are the moods?

**••• → Duygu Testi** in the app asks a person for 7 expressions and lets the glasses measure each one
(the average of 4 scans, before smoothing). Every reading is a line in `~/app/mood-tests.csv`: time,
person, expected, measured, confidence. No pictures are stored. The app shows the share of right
answers, also for only those above the confidence limit, and what each mood was confused with.

Posed expressions are easier than real ones, so say in a report that they were posed.

Measured on 25 December 2026 with 133 posed photos of 19 strangers, run through the whole program on the
Pi: 70% right (65% with the earlier model and crop), 74% when it was sure. Happy (18 of 19) and surprise
(17) are reliable; fear (9) and angry (10) are hard. Combining models, or the larger `enet_b2_8`, was
not better.

## Voices

Voices come from Microsoft's unofficial Edge service. If the built-in client fails, the `edge-tts`
tool is tried, when it is installed. `EMO_TTS=edge-tts` makes it the first choice.

## Tests

`bash dev.sh test --release` runs the unit tests on the Pi. `tests/rotation.py` measures recognition
on turned copies of the enrolled photos; it runs on the Pi, needs Python with OpenCV, and prints
numbers only.
