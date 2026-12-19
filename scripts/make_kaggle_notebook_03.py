"""Writes kaggle/omnifall_03_symbolic_gmdcsa24.ipynb (third Kaggle step: neck height from monocular depth,
symbolic V3 and its fusion with the neural stream, validation only)."""
import json
import os

CELLS = []


def md(s):
    CELLS.append(dict(cell_type="markdown", metadata={}, source=s.strip("\n")))


def code(s):
    CELLS.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n")))


md("""
# OmniFall step 3: symbolic stream from monocular depth (GMDCSA-24)

Neck height above the floor in metres from one RGB camera (Depth-Anything-V2 Metric Indoor for depth, Depth Pro
for the focal length, a RANSAC floor plane), then the symbolic V3 rules and their fusion with the step 2 neural
ensemble. Protocol: `reports/omnifall/PREREGISTRATION_symbolic.md`. **Validation only**: the test subject is
never read.

**Before running:** Settings → Accelerator: **GPU T4**, Internet: **On**, and two inputs
(Add Input → Your Work → Notebooks): the **step 1** notebook (videos and skeletons) and the **step 2** notebook
(neural validation predictions). Best way to run: **Save Version → Save & Run All (Commit)**.
""")

code("""
import os, sys, glob, json, shutil, subprocess
WORK = "/kaggle/working"
REPO = f"{WORK}/neuro-symbolic-fall-detection"
if not os.path.isdir(REPO):
    r = subprocess.run(["git", "clone", "-q", "-b", "omnifall",
                        "https://github.com/abdelrhmanmohammed164-cloud/neuro-symbolic-fall-detection.git", REPO])
    assert r.returncode == 0, "could not clone branch omnifall"
CODE = f"{REPO}/fall_detection_models/code/stgcn_urfd"
sys.path.insert(0, CODE); os.chdir(CODE)
try:
    from transformers import DepthProForDepthEstimation, AutoModelForDepthEstimation  # noqa: F401
except Exception:
    !pip install -q -U "transformers>=4.52"
!python tests_monocular_height.py
!python tests_omnifall.py
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available())
assert torch.cuda.is_available(), "no GPU: Settings > Accelerator = GPU T4"
""")

md("## 1. Inputs")
code("""
def find(pattern, what):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert hits, f"{what} not found: add the step 1 and step 2 notebooks as inputs"
    return hits[0]
NPY = os.path.dirname(find("omnifall_npy/sequence_labels.csv", "step 1 skeletons"))
VIDEO_ROOT = os.path.dirname(os.path.dirname(find("GMDCSA24/video", "step 1 videos")))
SEGMENTS = find("omnifall_npy/segments_*.json", "segments")
SPLIT = find("omnifall_npy/split_*.json", "split")
NEURAL = find("val_frames_ensemble_gmdcsa24.csv", "step 2 neural predictions")
HEIGHTS = f"{WORK}/heights_gmdcsa24"
for k, v in dict(NPY=NPY, VIDEO_ROOT=VIDEO_ROOT, SEGMENTS=SEGMENTS, SPLIT=SPLIT, NEURAL=NEURAL).items():
    print(f"{k:10s} {v}")
n_vid = len(glob.glob(f"{VIDEO_ROOT}/GMDCSA24/video/**/*.mp4", recursive=True))
print(n_vid, "videos"); assert n_vid == 160
""")

md("""
## 2. Neck height from monocular depth (GPU)
About 40 000 frames. Resumable: finished videos are skipped if the session restarts.
""")
code("""
!python -u monocular_neck_height.py --npy_dir {NPY} --segments {SEGMENTS} --video_root {VIDEO_ROOT} \\
    --out_dir {HEIGHTS} --device cuda --batch 8
""")

md("## 2b. Save the heights right away")
code("""
shutil.make_archive(f"{WORK}/heights_gmdcsa24", "zip", HEIGHTS)
rep = json.load(open(f"{HEIGHTS}/height_report.json")) if os.path.exists(f"{HEIGHTS}/height_report.json") else []
import pandas as pd
R = pd.DataFrame(rep)
if len(R):
    print(R[["valid", "median_h", "floor_rms_cm", "focal_px"]].describe().round(3))
    print(R["focal"].value_counts())
    print("videos without a floor plane:", R.loc[~R.plane_ok, "name"].tolist())
""")

md("""
## 3. Sanity check, symbolic rules and fusion (validation only)
The sanity gate is checked first (pre-registered): upright frames 1.0 to 1.8 m, fallen/lying at most 0.6 m.
""")
code("""
OUT = f"{WORK}/symbolic_gmdcsa24"
!python -u evaluate_symbolic_omnifall.py --npy_dir {NPY} --heights_dir {HEIGHTS} --segments {SEGMENTS} \\
    --split {SPLIT} --neural_csv {NEURAL} --out_dir {OUT}
""")

code("""
import numpy as np, matplotlib.pyplot as plt
split = json.load(open(SPLIT))["folds"][0]
lab = {n: np.load(f"{NPY}/{n}_frame_labels.npy") for n in split["val"]}
show = [n for n in split["val"] if lab[n].any()][:3] + [n for n in split["val"] if not lab[n].any()][:2]
fig, axes = plt.subplots(len(show), 1, figsize=(10, 2.2 * len(show)))
for ax, n in zip(axes, show):
    h = np.load(f"{HEIGHTS}/{n}_height.npz")["height_m"]; t = np.arange(len(h)) / 30
    ax.plot(t, h, lw=1, label="neck height (m)"); ax.axhline(0.6, ls=":", c="k")
    ax.fill_between(t, 0, 2, where=lab[n] == 1, alpha=.2, color="red", label="fall / fallen")
    ax.set_ylim(0, 2); ax.set_title(n, fontsize=9)
axes[0].legend(fontsize=8); plt.xlabel("s"); plt.tight_layout(); plt.show()
""")

md("## 4. Save")
code("""
shutil.make_archive(f"{WORK}/symbolic_gmdcsa24", "zip", OUT)
print(sorted(os.listdir(WORK)))
""")

nb = dict(cells=CELLS, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                                     language_info=dict(name="python")), nbformat=4, nbformat_minor=5)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kaggle", "omnifall_03_symbolic_gmdcsa24.ipynb")
os.makedirs(os.path.dirname(out), exist_ok=True)
for c in nb["cells"]:
    c["source"] = [l + "\n" for l in c["source"].split("\n")]
    c["source"][-1] = c["source"][-1].rstrip("\n")
json.dump(nb, open(out, "w"), indent=1)
print(out)
