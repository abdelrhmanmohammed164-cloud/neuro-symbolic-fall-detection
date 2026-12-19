"""Writes kaggle/omnifall_04_test_gmdcsa24.ipynb (fourth Kaggle step: the one test evaluation of the models
fixed on validation: neural ensemble, primary symbolic, chosen fusion)."""
import json
import os

CELLS = []


def md(s):
    CELLS.append(dict(cell_type="markdown", metadata={}, source=s.strip("\n")))


def code(s):
    CELLS.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n")))


md("""
# OmniFall step 4: test subject, evaluated once (GMDCSA-24)

Models fixed before this step (`reports/omnifall/PREREGISTRATION_symbolic.md`, validation results of steps 2 and 3):
- **neural**: mean of the 3 ST-GCN seeds from step 2
- **symbolic (primary)**: URFD fold-0 D, not refitted
- **fusion (chosen on validation)**: neural AND refit D (delta 0.30, thresholds from the training subjects)

Nothing is trained or tuned here. Before the test subject is read, the notebook checks that the step 2 weights
reproduce the stored validation probabilities and that the refit gives the step 3 thresholds.

**Inputs** (Add Input → Your Work → Notebooks): step 1, step 2 and step 3 notebooks. Accelerator: GPU T4.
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
!python tests_omnifall.py
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available())
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
""")

md("## 1. Inputs")
code("""
def find(pattern, what):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert hits, f"{what} not found: add the step 1, 2 and 3 notebooks as inputs"
    return hits[0]
NPY = os.path.dirname(find("omnifall_npy/sequence_labels.csv", "step 1 skeletons"))
SEGMENTS = find("omnifall_npy/segments_*.json", "segments")
SPLIT = find("omnifall_npy/split_*.json", "split")
ck = sorted(glob.glob("/kaggle/input/**/fold0/best_checkpoint.pt", recursive=True))
if len(ck) >= 3:
    RUNS = os.path.commonpath(ck)
else:
    RUNS = f"{WORK}/runs_gmdcsa24"
    shutil.unpack_archive(find("runs_gmdcsa24.zip", "step 2 runs"), RUNS)
h = sorted(glob.glob("/kaggle/input/**/heights_gmdcsa24/*_height.npz", recursive=True))
if len(h) >= 160:
    HEIGHTS = os.path.dirname(h[0])
else:
    HEIGHTS = f"{WORK}/heights_gmdcsa24"
    shutil.unpack_archive(find("heights_gmdcsa24.zip", "step 3 heights"), HEIGHTS)
VAL_SUMMARY = find("symbolic_gmdcsa24/summary.json", "step 3 summary")
for k, v in dict(NPY=NPY, SEGMENTS=SEGMENTS, SPLIT=SPLIT, RUNS=RUNS, HEIGHTS=HEIGHTS, VAL_SUMMARY=VAL_SUMMARY).items():
    print(f"{k:12s} {v}")
print(len(glob.glob(f"{RUNS}/**/best_checkpoint.pt", recursive=True)), "seeds,",
      len(glob.glob(f"{HEIGHTS}/*_height.npz")), "height files")
""")

md("## 2. Test evaluation (once)")
code("""
OUT = f"{WORK}/test_gmdcsa24"
!python -u evaluate_test_omnifall.py --npy_dir {NPY} --runs_dir {RUNS} --heights_dir {HEIGHTS} \\
    --segments {SEGMENTS} --split {SPLIT} --val_summary {VAL_SUMMARY} --out_dir {OUT} --device {DEVICE}
""")

md("## 3. Save")
code("""
shutil.make_archive(f"{WORK}/test_gmdcsa24", "zip", OUT)
print(sorted(os.listdir(WORK)))
""")

nb = dict(cells=CELLS, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                                     language_info=dict(name="python")), nbformat=4, nbformat_minor=5)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kaggle", "omnifall_04_test_gmdcsa24.ipynb")
os.makedirs(os.path.dirname(out), exist_ok=True)
for c in nb["cells"]:
    c["source"] = [l + "\\n" for l in c["source"].split("\\n")]
    c["source"][-1] = c["source"][-1].rstrip("\\n")
json.dump(nb, open(out, "w"), indent=1)
print(out)
