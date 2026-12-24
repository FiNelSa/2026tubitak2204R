#!/usr/bin/env python3
"""Turns the enrolled photos like a rotated camera would and scores `emo analyze` (run on the Pi).

usage: python rotation.py <rust-binary> 0,45,90,180
Prints numbers only; the photos never leave the Pi.
"""
import cv2,glob,json,os,subprocess,sys,tempfile,shutil
import numpy as np
B=sys.argv[1];angles=[int(a) for a in sys.argv[2].split(",")]
D=os.path.expanduser("~/app");t=tempfile.mkdtemp();jobs=[]
for i,p in enumerate(sorted(glob.glob(D+"/faces/*/*.jpg"))):
  im=cv2.imread(p);h,w=im.shape[:2]
  for a in angles:
    # same 1920x1080 sensor, scene scaled so that it still fits when turned
    r=np.radians(a);k=min(w/(w*abs(np.cos(r))+h*abs(np.sin(r))),h/(w*abs(np.sin(r))+h*abs(np.cos(r)))) if a%180 else 1
    k=max(k,.75) # keep faces reasonably large; edges may be cut like with a real camera
    o=cv2.warpAffine(im,cv2.getRotationMatrix2D((w/2,h/2),a,k),(w,h),borderMode=cv2.BORDER_REPLICATE)
    q=f"{t}/{i}_{a}.jpg";cv2.imwrite(q,o,[1,92]);jobs.append((q,a,p.split("/")[-2],i))
out=subprocess.run([B,"analyze",*[j[0] for j in jobs]],env={**os.environ,"EMO_HOME":D},capture_output=True,text=True)
R={r["path"]:r for r in map(json.loads,[l for l in out.stdout.splitlines() if l[:1]=="{"])}
base={}
S={a:dict(n=0,found=0,right=0,wrong=0,mood=0,diff=[],extra=0) for a in angles}
for q,a,name,i in jobs:
  s=S[a];s["n"]+=1;F=R[q]["faces"]
  if not F: continue
  s["found"]+=1;s["extra"]+=len(F)-1
  f=max(F,key=lambda f:f["bbox"][2]*f["bbox"][3])
  s["right"]+=any(g["name"]==name for g in F);s["wrong"]+=any(g["name"] not in(None,name) for g in F)
  if a==0: base[i]=f["probs"]
  if i in base:
    b=base[i];s["mood"]+=max(b,key=b.get)==max(f["probs"],key=f["probs"].get);s["diff"].append(max(abs(b[k]-f["probs"][k]) for k in b))
print("angle  found right wrong same-mood  mood-diff extra")
for a,s in S.items(): print(f"{a:5} {s['found']:3}/{s['n']} {s['right']:5} {s['wrong']:5} {s['mood']:6} {np.mean(s['diff'] or [0]):10.0f} {s['extra']:5}")
print("median ms",np.median([r["ms"] for r in R.values()]));shutil.rmtree(t)
