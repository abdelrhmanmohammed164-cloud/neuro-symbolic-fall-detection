"""Writes kaggle/omnifall_01_gmdcsa24.ipynb (first Kaggle step: GMDCSA-24 from OmniFall)."""
import json
import os

CELLS = []


def md(s):
    CELLS.append(dict(cell_type="markdown", metadata={}, source=s.strip("\n")))


def code(s):
    CELLS.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n")))


md("""
# OmniFall step 1: GMDCSA-24

First run of the pipeline on OmniFall data. It checks the real OmniFall labels, downloads GMDCSA-24,
turns every video into skeleton files (RTMO-l, 30 fps) and checks the result.

**Before running:** Settings → Accelerator: **GPU T4**, Internet: **On**.
Best way to run: **Save Version → Save & Run All (Commit)**. It runs on Kaggle's side even if the
laptop sleeps, and the output files stay with the version.
Runtime is about 15 to 25 minutes. Outputs go to `/kaggle/working/omnifall_npy` (a few MB) and are
zipped at the end.
""")

code("""
import os, sys, json, subprocess, glob
WORK = "/kaggle/working"
ROOT = f"{WORK}/omnifall"                 # videos: {ROOT}/{dataset}/video/{path}.mp4
OUT = f"{WORK}/omnifall_npy"
os.makedirs(ROOT, exist_ok=True); os.makedirs(OUT, exist_ok=True)
!pip install -q omnifall rtmlib
# rtmlib pulls in the CPU build of onnxruntime, which hides the GPU build: swap them
!pip uninstall -y -q onnxruntime onnxruntime-gpu
!pip install -q onnxruntime-gpu
# let onnxruntime find the CUDA / cuDNN libraries that ship as pip packages
libdirs = sorted(glob.glob("/usr/local/lib/python3*/dist-packages/nvidia/*/lib"))
os.environ["LD_LIBRARY_PATH"] = ":".join(libdirs + [os.environ.get("LD_LIBRARY_PATH", "")])
print(len(libdirs), "nvidia lib folders added to LD_LIBRARY_PATH")
chk = subprocess.run([sys.executable, "-c", "import onnxruntime as o; print(o.__version__, o.get_available_providers())"],
                     capture_output=True, text=True)
print(chk.stdout, chk.stderr[-500:])
assert "CUDAExecutionProvider" in chk.stdout, "onnxruntime-gpu is not active; stopping before a slow CPU run"
""")

md("## 1. Project code (branch `omnifall`)")
code("""
REPO = f"{WORK}/neuro-symbolic-fall-detection"
if not os.path.exists(REPO):
    r = subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", "omnifall",
                        "https://github.com/abdelrhmanmohammed164-cloud/neuro-symbolic-fall-detection", REPO])
    if r.returncode != 0:                                  # fallback: code uploaded as a Kaggle dataset
        src = glob.glob("/kaggle/input/*/neuro-symbolic-fall-detection")
        assert src, "branch omnifall not on GitHub and no uploaded copy in /kaggle/input"
        subprocess.run(["cp", "-r", src[0], REPO], check=True)
CODE = f"{REPO}/fall_detection_models/code/stgcn_urfd"
sys.path.insert(0, CODE); os.chdir(CODE)
!python tests_omnifall.py
""")

md("## 2. RTMO-l weights (same model as the URFD runs)")
code("""
W = f"{WORK}/weights"; os.makedirs(W, exist_ok=True)
if not glob.glob(f"{W}/**/end2end.onnx", recursive=True):
    !wget -q -O {W}/rtmo-l.zip https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/rtmo-l_16xb16-600e_body7-640x640-b37118ce_20231211.zip
    !cd {W} && unzip -q -o rtmo-l.zip
RTMO = glob.glob(f"{W}/**/end2end.onnx", recursive=True)[0]
print(RTMO)

# RTMO must run on the GPU: on the CPU the 160 videos take hours instead of minutes
import onnxruntime as ort
print("onnxruntime", ort.__version__, ort.get_available_providers())
sess = ort.InferenceSession(RTMO, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
print("RTMO session providers:", sess.get_providers())
if "CUDAExecutionProvider" not in sess.get_providers():
    print("WARNING: RTMO is on the CPU. Check Settings > Accelerator = GPU T4, then restart the session.")
del sess
""")

md("""
## 3. Check the real OmniFall labels before using them
Stops with an error if anything does not match what our code assumes.
""")
code("""
import numpy as np, pandas as pd, omnifall
import omnifall_data as OD

CONFIG = "gmdcsa24-cs"
parts = OD.load_config(CONFIG)
print({k: len(v) for k, v in parts.items()}, "segments per part")
df = pd.concat([pd.DataFrame(v).assign(part=k) for k, v in parts.items()], ignore_index=True)

assert {"path", "label", "start", "end", "subject", "cam", "dataset"} <= set(df.columns), df.columns
assert set(df["dataset"]) == {"GMDCSA24"}, set(df["dataset"])
assert df["label"].between(0, 15).all(), "label outside the 16 classes"
assert (df["end"] > df["start"]).all(), "segment with end <= start"
assert list(OD.ACTIVITY_LABELS) == list(omnifall.ACTIVITY_LABELS), "class order changed in the package"

vids = OD.group_videos(df.to_dict("records"))
split = OD.build_split(parts, CONFIG)                        # raises if a video is in two parts
f = split["folds"][0]
print("videos: train", len(f["train"]), "val", len(f["val"]), "test", len(f["test"]))
subj = {p: set(df[df.part == p]["subject"]) for p in df.part.unique()}
print("subjects per part:", subj)
assert not (subj["train"] & subj.get("test", set())), "a subject is in train and test"

df["cls"] = df["label"].map(lambda i: OD.ACTIVITY_LABELS[i])
df["dur"] = df["end"] - df["start"]
print(df.groupby("cls")["dur"].agg(["count", "sum"]).sort_values("sum", ascending=False).round(1))
fall_videos = sum(any(OD.is_fall_class(l) for l, _, _ in v["segments"]) for v in vids.values())
print(f"{len(vids)} videos, {fall_videos} contain fall/fallen frames")

os.makedirs(f"{REPO}/splits", exist_ok=True)
json.dump(split, open(f"{WORK}/split_{CONFIG}.json", "w"), indent=1)
json.dump(vids, open(f"{WORK}/segments_{CONFIG}.json", "w"))
""")

md("## 4. Download GMDCSA-24 (about 1 GB, from GitHub)")
code("""
vdir = f"{ROOT}/GMDCSA24/video"; os.makedirs(vdir, exist_ok=True)
omnifall.prepare("GMDCSA24", consent=True, video_dir=vdir)
missing = [n for n, v in vids.items() if not os.path.exists(f"{ROOT}/{v['dataset']}/video/{v['path']}.mp4")]
print(len(vids) - len(missing), "of", len(vids), "videos found;", len(missing), "missing", missing[:5])
assert not missing
""")

md("## 5. Skeletons at 30 fps (RTMO-l on the GPU)")
code("""
!python -u preprocess_omnifall.py --segments {WORK}/segments_{CONFIG}.json --video_root {ROOT} \\
    --out_dir {OUT} --rtmo {RTMO} --device cuda --datasets GMDCSA24
""")

md("## 5b. Save right away (so a failed check below loses nothing)")
code("""
import shutil
for fn in (f"split_{CONFIG}.json", f"segments_{CONFIG}.json"):
    shutil.copy(f"{WORK}/{fn}", OUT)
shutil.make_archive(f"{WORK}/omnifall_gmdcsa24_npy", "zip", OUT)
print(len(glob.glob(f"{OUT}/*_meta.json")), "videos saved in /kaggle/working/omnifall_gmdcsa24_npy.zip")
""")

md("""
## 6. Check the output
""")
code("""
from dataset import load_sequences
metas = [json.load(open(p)) for p in sorted(glob.glob(f"{OUT}/*_meta.json"))]
m = pd.DataFrame(metas)
m["person_rate"] = m["person_frames"] / m["src_frames"]
m["is_fall_video"] = m["name"].str.contains("__Fall__")
print(len(m), "videos processed")
print(m[["src_fps", "frames", "label_coverage", "person_rate"]].describe().round(3))
print(m.groupby("is_fall_video")["fall_frames"].agg(["count", "min", "mean", "max"]))

assert len(m) == len(vids), "some videos were not processed"
# OmniFall segments can stop a little before the end of a video; those frames get label 0.
part = m[m.label_coverage < 0.95]
print(len(part), "videos with label coverage < 0.95 (frames without a segment count as not-fall):")
print(part[["name", "frames", "label_coverage"]].to_string(index=False) if len(part) else "-")
assert (m["label_coverage"] >= 0.5).all(), "a video is mostly unlabelled"
# The file name is not the label: OmniFall gives some "Fall" recordings no fall/fallen segment
# (GMDCSA24 Subject_2 Fall_03). The labels decide; list such videos instead of stopping.
nofall = m[m.is_fall_video & (m.fall_frames == 0)]
print(len(nofall), '"Fall" videos with no fall/fallen segment in the OmniFall labels:', nofall["name"].tolist())
assert m.loc[m.is_fall_video, "fall_frames"].gt(0).mean() > 0.9, "most Fall videos have no fall frame: labels broken?"
low = m[m.person_rate < 0.8]
print(len(low), "videos with a person in < 80% of frames:", low["name"].tolist()[:10])

seqs = load_sequences(OUT)
assert all(s["data"].shape[0] == 3 and s["data"].shape[2] == 14 for s in seqs)
print(sum(s["label"] for s in seqs), "fall videos /", len(seqs), "loaded by dataset.py")
""")

code("""
import matplotlib.pyplot as plt
s = next(s for s in seqs if s["label"] == 1)
x = s["data"]; fl = s["frame_labels"]; t = np.arange(x.shape[1]) / 30
fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(t, np.where(x[2, :, 1, 0] > 0, x[1, :, 1, 0], np.nan), label="neck y (image, down = larger)")
ax.fill_between(t, 0, 1, where=fl == 1, alpha=.2, color="red", transform=ax.get_xaxis_transform(), label="fall / fallen")
ax.set_xlabel("s"); ax.legend(); ax.set_title(s["name"]); plt.show()
""")

md("## 7. Save")
code("""
import shutil
for fn in (f"split_{CONFIG}.json", f"segments_{CONFIG}.json"):
    shutil.copy(f"{WORK}/{fn}", OUT)
shutil.make_archive(f"{WORK}/omnifall_gmdcsa24_npy", "zip", OUT)
print("download /kaggle/working/omnifall_gmdcsa24_npy.zip, or add /kaggle/working as a private Kaggle dataset")
""")

nb = dict(cells=CELLS, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                                     language_info=dict(name="python")), nbformat=4, nbformat_minor=5)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kaggle", "omnifall_01_gmdcsa24.ipynb")
os.makedirs(os.path.dirname(out), exist_ok=True)
for c in nb["cells"]:
    c["source"] = [l + "\n" for l in c["source"].split("\n")]
    c["source"][-1] = c["source"][-1].rstrip("\n")
json.dump(nb, open(out, "w"), indent=1)
print(out)
