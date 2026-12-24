#!/usr/bin/env python3
"""Compares the Rust program with the Python version on the same photos (run on the Pi).

usage: python parity.py <python-app-dir> <rust-binary> <data-dir>
Prints numbers only; the photos never leave the Pi. Rotated cameras are covered by rotation.py: Python
cannot handle them.
"""
import glob, json, os, subprocess, sys, tempfile, time

app, binary, data = map(os.path.abspath, sys.argv[1:4])
sys.path.insert(0, app)
os.chdir(app)
import cv2
import numpy as np
import main
from face_memory import FaceMemory, YUNET, auto_rotate_upright

tmp = tempfile.mkdtemp()
paths = []
for i, p in enumerate(sorted(glob.glob(data + "/faces/*/*.jpg"))):
    img = cv2.imread(p)
    h, w = img.shape[:2]
    tilt = cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), 25, 1), (w, h))
    for kind, v in {"asis": img, "tilt": tilt, "dark": (img * 0.5).astype(np.uint8)}.items():
        if kind != "asis" and i % 3:
            continue
        out = f"{tmp}/{i:02d}-{kind}.jpg"
        cv2.imwrite(out, v, [cv2.IMWRITE_JPEG_QUALITY, 95])
        paths.append(out)

rust = {}
for line in subprocess.run([binary, "analyze", "--enroll", *paths], env={**os.environ, "EMO_HOME": data},
                           capture_output=True, text=True, check=True).stdout.splitlines():
    if line.startswith("{"):
        r = json.loads(line)
        rust[r["path"]] = r

main.init_emotion()
mem = main.memory = FaceMemory()


class ShrinkRecheck:
    """The Rust version shrinks a face crop to 320 px before checking it again; do the same here."""
    def __init__(self):
        self.det = cv2.FaceDetectorYN.create(main.MODEL, "", (960, 540), main.SCORE_THR)

    def setInputSize(self, size):
        pass

    def detect(self, img):
        self.small, s = img, 320 / max(img.shape[:2])
        if img.shape[:2] != (540, 960) and s < 1:
            self.small = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
        self.det.setInputSize((self.small.shape[1], self.small.shape[0]))
        return self.det.detect(self.small)


det = ShrinkRecheck()
edet = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.8)
bad, sims, esims, dprob, tp, tr = 0, [], [], [], [], []
for p in paths:
    img, r = cv2.imread(p), rust[p]
    t = time.time()
    found, _ = main.find_faces(det, img)
    py = []
    for f in found:
        det.detect(f["crop"])
        small = det.small
        py.append((f["box_norm"], mem.identify(small, f["row"]), main.emotion_probs(f["crop"]), mem.embed(small, f["row"])))
    tp.append((time.time() - t) * 1000); tr.append(r["ms"])
    note = []
    if len(py) != len(r["faces"]):
        note.append(f"faces py={len(py)} rust={len(r['faces'])}")
    for box, name, probs, v in py:
        if not r["faces"]:
            break
        f = min(r["faces"], key=lambda f: abs(f["bbox"][0] - box[0]) + abs(f["bbox"][1] - box[1]))
        sims.append(float(np.dot(v, f["embedding"])))
        d = max(abs(probs[k] - f["probs"][k]) for k in probs)
        dprob.append(d)
        a, b = max(probs, key=probs.get), max(f["probs"], key=f["probs"].get)
        if a != b:
            note.append(f"mood {a} {probs[a]:.0f}% / {b} {f['probs'][b]:.0f}%")
        if name != f["name"]:
            note.append("NAME differs")
        if sims[-1] < 0.99:
            note.append(f"sim {sims[-1]:.4f}")
    small, faces = auto_rotate_upright(edet, img, target_w=640)
    e = mem.embed(small, faces[0]) if len(faces) == 1 else None
    if (e is None) != (r["enroll"] is None):
        note.append(f"enroll py={e is not None} rust={r['enroll'] is not None}")
    elif e is not None:
        esims.append(float(np.dot(e, r["enroll"])))
    bad += bool(note)
    print(os.path.basename(p), "OK" if not note else "; ".join(note))
print(f"\n{len(paths)} photos, {bad} with differences")
print(f"embedding similarity: min {min(sims):.4f} mean {np.mean(sims):.4f} | enroll: min {min(esims):.4f}")
print(f"emotion: largest difference {max(dprob):.1f} points, mean {np.mean(dprob):.1f}")
print(f"time per photo: python {np.median(tp):.0f} ms, rust {np.median(tr):.0f} ms")
