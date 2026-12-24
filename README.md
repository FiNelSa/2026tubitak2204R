# Sosyal Gözlük, Rust version (Raspberry Pi 4)

Finds faces with the camera, recognises people, and says their mood in Turkish. It replaces the
Python services on the Pi. The Android app is unchanged and works with either version.

## Install or update

On the Pi, with the [Python repo](https://github.com/FiNelSa/2026tubitak2204) in `~/app`:

```bash
bash ~/app/update.sh rust     # newest build of this repo's main branch
bash ~/app/update.sh python   # Python version
bash ~/app/update.sh          # asks; without a terminal it keeps the current one
```

Both versions share the data in `~/app` (`faces.json`, `faces/`, `sounds/`, `backups/`,
`distance.json`), so switching loses nothing. The phone app (APK) is
attached to the versioned releases.

## Develop

From the PC, in this folder. The Pi builds the program, so the PC needs no Rust:

```bash
bash dev.sh install      # copy to the Pi, build, install, restart if Rust is active
```

To ship a change, push it to `main`. GitHub tests and builds it (`.github/workflows/build.yml`), and
`update.sh rust` installs it once the build is green. A failed build leaves the previous one in place.

On the Pi, from `~/app`: `~/app-rust/bin/emo` lists the commands. Logs: `journalctl -u emo -f`.

## Code

| File | Job |
|---|---|
| `main.rs` | commands and the scan loop |
| `config.rs` | every setting |
| `camera.rs`, `img.rs` | newest camera frame; JPEG, resize, rotate |
| `models.rs`, `onnx_patch.rs` | YuNet, SFace and HSEmotion on ONNX Runtime |
| `vision.rs` | find faces at any rotation and turn them upright |
| `tracker.rs` | smoothing and deciding what to say |
| `audio.rs`, `tts.rs` | playing and creating voice files |
| `store.rs`, `mgmt.rs` | known faces; add, rename, delete, backup |
| `bt.rs`, `stream.rs`, `wifi.rs` | phone commands, camera stream and photos, Wi-Fi |

## Differences from Python

- Names are checked on the Pi. In Python, `DELETE ..` could wipe the app folder.
- A face crop is shrunk to 320 px before its second detection. At full size YuNet missed 14 of 30
  close-up test faces; at 320 px it missed none.
- Works at any camera rotation. YuNet reports an upright-looking face even on an upside-down head, so
  the program compares its scores at 8 angles instead of trusting its landmarks. It remembers the
  camera's angle and, when nobody is found, tries one other angle per scan.
- Scans every 0.6 s instead of 1.0 s (`PERIOD`).
- The stream is drawn only while someone watches.
- `LIST` and `STATUS` do not load the models. `QUIT` closes the connection.
- Enrolling fails, instead of reporting success, when no face was visible.
- Unknown people are announced as "Bilinmiyor" once `sounds/bilinmiyor.wav` exists (`emo gen-voices`).
- No DeepFace, OpenCV, ffmpeg, pybluez or `bluetoothd --compat`.

As in Python, the camera stream and photos on port 8080 have **no password**: anyone on the same
Wi-Fi can see them and delete photos.

## Voices

Voices come from Microsoft's unofficial Edge service. If the built-in client fails, the Python
`edge-tts` tool is tried automatically. `EMO_TTS=edge-tts` makes it the first choice.

## Tests

`bash dev.sh test --release` runs the unit tests on the Pi. `tests/parity.py` compares results with
the Python version on real photos, and `tests/rotation.py` measures recognition on turned copies of
them. Both run on the Pi and print numbers only.
