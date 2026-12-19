"""Writes kaggle/omnifall_02_train_gmdcsa24.ipynb (second Kaggle step: train the ST-GCN neural stream on
the GMDCSA-24 skeletons made by step 1). Validation only: the test part is never loaded."""
import json
import os

CELLS = []


def md(s):
    CELLS.append(dict(cell_type="markdown", metadata={}, source=s.strip("\n")))


def code(s):
    CELLS.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n")))


md("""
# OmniFall step 2: train the neural stream on GMDCSA-24

Trains the two-stream ST-GCN on the skeletons from step 1, with the same settings as the final URFD models
(neck-centred windows, checkpoint by validation MCC, seeds 42, 43 and 44), on the official OmniFall split
`gmdcsa24-cs` (train: subjects 1 and 3, validation: subject 2, test: subject 4).

**The test part is never loaded** (`train.py --no_test`). All numbers here are validation numbers. The test
subject is evaluated once, later, after every setting is fixed.

**Before running:** Settings → Accelerator: **GPU T4**, Internet: **On**, and
**Add Input → Your Work → Notebooks → the step 1 notebook** (its output holds `omnifall_npy/`).
Best way to run: **Save Version → Save & Run All (Commit)**.
""")

code("""
import os, sys, glob, json, shutil, subprocess
WORK = "/kaggle/working"
REPO = f"{WORK}/neuro-symbolic-fall-detection"
if not os.path.isdir(REPO):
    r = subprocess.run(["git", "clone", "-q", "-b", "omnifall",
                        "https://github.com/abdelrhmanmohammed164-cloud/neuro-symbolic-fall-detection.git", REPO])
    if r.returncode:
        src = glob.glob("/kaggle/input/**/neuro-symbolic-fall-detection", recursive=True)
        assert src, "branch omnifall not on GitHub and no uploaded copy in /kaggle/input"
        shutil.copytree(src[0], REPO)
CODE = f"{REPO}/fall_detection_models/code/stgcn_urfd"
sys.path.insert(0, CODE); os.chdir(CODE)
!python tests_omnifall.py
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
assert torch.cuda.is_available(), "no GPU: Settings > Accelerator = GPU T4"
""")

md("## 1. Find the step 1 skeletons")
code("""
hits = sorted(glob.glob("/kaggle/input/**/sequence_labels.csv", recursive=True))
if hits:
    DATA = os.path.dirname(hits[0])
else:   # only the zip was attached
    zips = sorted(glob.glob("/kaggle/input/**/omnifall_gmdcsa24_npy.zip", recursive=True))
    assert zips, "attach the output of the step 1 notebook (Add Input > Your Work > Notebooks)"
    DATA = f"{WORK}/omnifall_npy"
    shutil.unpack_archive(zips[0], DATA)
SPLIT = glob.glob(f"{DATA}/split_*.json")
assert len(SPLIT) == 1, SPLIT
SPLIT = SPLIT[0]
split = json.load(open(SPLIT))
fold = split["folds"][0]
print("data:", DATA)
print("split:", split["mode"], {k: len(fold[k]) for k in ("train", "val", "test")})
""")

md("## 2. Checks before training")
code("""
import numpy as np, pandas as pd
from dataset import load_sequences
seqs = load_sequences(DATA)
by = {s["name"]: s for s in seqs}
for part in ("train", "val", "test"):
    missing = [n for n in fold[part] if n not in by]
    assert not missing, f"{part}: {len(missing)} split videos have no skeleton file, e.g. {missing[:3]}"
assert not (set(fold["train"]) & set(fold["val"])) and not (set(fold["train"]) & set(fold["test"]))
subj = lambda n: n.split("__")[1]
print({p: sorted({subj(n) for n in fold[p]}) for p in ("train", "val", "test")})
assert not ({subj(n) for n in fold["train"]} & {subj(n) for n in fold["test"]}), "a subject is in train and test"
for s in seqs:
    assert s["data"].shape[0] == 3 and s["data"].shape[2] == 14 and len(s["frame_labels"]) == s["data"].shape[1]
rows = []
for p in ("train", "val"):
    fl = np.concatenate([by[n]["frame_labels"] for n in fold[p]])
    rows.append(dict(part=p, videos=len(fold[p]), fall_videos=sum(by[n]["label"] for n in fold[p]),
                     frames=len(fl), fall_frames=int((fl == 1).sum()), fall_rate=round(float((fl == 1).mean()), 3)))
print(pd.DataFrame(rows).to_string(index=False))
""")

md("""
## 3. Train three seeds (validation only)
Same settings as the URFD models: `--norm_mode window_center --select val_mcc`, paper defaults otherwise
(Adadelta, 50 epochs, batch 256, window 80 frames = 2.7 s at 30 fps). Each run resumes if the session restarts.
""")
code("""
RUNS = f"{WORK}/runs_gmdcsa24"
SEEDS = [42, 43, 44]
for seed in SEEDS:
    print(f"--- seed {seed}", flush=True)
    r = subprocess.run([sys.executable, "-u", "train.py", "--data_dir", DATA, "--split_file", SPLIT,
                        "--out_dir", f"{RUNS}/seed{seed}", "--seed", str(seed), "--device", "cuda",
                        "--no_test", "--select", "val_mcc", "--norm_mode", "window_center"],
                       capture_output=True, text=True)
    keep = [l for l in (r.stdout + r.stderr).splitlines()
            if "INFO" in l and ("epoch" in l or "VALIDATION" in l or "fold 0:" in l)]
    print("\\n".join(keep if len(keep) <= 7 else keep[:1] + ["..."] + keep[-5:]))
    if r.returncode:
        print(r.stderr[-3000:]); raise SystemExit(f"seed {seed} failed")
""")

md("## 4. Validation results")
code("""
def metrics(y, p, thr=0.5):
    y = np.asarray(y).astype(int); q = (np.asarray(p) >= thr).astype(int)
    tp = int(((q == 1) & (y == 1)).sum()); fp = int(((q == 1) & (y == 0)).sum())
    fn = int(((q == 0) & (y == 1)).sum()); tn = int(((q == 0) & (y == 0)).sum())
    pr = tp / (tp + fp) if tp + fp else float("nan"); rc = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, precision=round(pr, 3), recall=round(rc, 3),
                specificity=round(tn / (tn + fp), 3) if tn + fp else float("nan"), F1=round(f1, 3), MCC=round(mcc, 3))

res, frames = [], []
for seed in SEEDS:
    r = json.load(open(f"{RUNS}/seed{seed}/fold0/val_result.json"))
    assert r["test_evaluated"] is False
    f = pd.DataFrame(r["frames"]); f["seed"] = seed; frames.append(f)
    v = f.groupby("sequence").agg(label=("label", "max"), prob=("prob", "max"))
    res.append(dict(model=f"seed {seed}", best_epoch=r["best_epoch"], level="frame", **metrics(f.label, f.prob)))
    res.append(dict(model=f"seed {seed}", best_epoch=r["best_epoch"], level="video", **metrics(v.label, v.prob)))
F = pd.concat(frames)
ens = F.groupby(["sequence", "frame"]).agg(label=("label", "first"), prob=("prob", "mean")).reset_index()
v = ens.groupby("sequence").agg(label=("label", "max"), prob=("prob", "max"))
res.append(dict(model="mean of 3", best_epoch="", level="frame", **metrics(ens.label, ens.prob)))
res.append(dict(model="mean of 3", best_epoch="", level="video", **metrics(v.label, v.prob)))
R = pd.DataFrame(res)
print("VALIDATION, subject 2 (", len(v), "videos,", int(v.label.sum()), "with a fall )")
print(R.to_string(index=False))
R.to_csv(f"{WORK}/val_results_gmdcsa24.csv", index=False)
ens.to_csv(f"{WORK}/val_frames_ensemble_gmdcsa24.csv", index=False)
""")

code("""
wrong = v[(v.prob >= 0.5) != (v.label == 1)].sort_values("prob")
print(len(wrong), "validation videos wrong at video level (ensemble):")
print(wrong.round(3).to_string() if len(wrong) else "-")
""")

code("""
import matplotlib.pyplot as plt
fall = [n for n in fold["val"] if by[n]["label"] == 1][:3] + [n for n in fold["val"] if by[n]["label"] == 0][:1]
fig, axes = plt.subplots(len(fall), 1, figsize=(10, 2.2 * len(fall)), sharex=False)
for ax, n in zip(np.atleast_1d(axes), fall):
    e = ens[ens.sequence == n].sort_values("frame"); t = e.frame / 30
    ax.plot(t, e.prob, label="fall probability (mean of 3)")
    ax.fill_between(t, 0, 1, where=e.label == 1, alpha=.2, color="red", label="fall / fallen label")
    ax.axhline(0.5, ls=":", c="k"); ax.set_ylim(0, 1); ax.set_title(n, fontsize=9)
np.atleast_1d(axes)[0].legend(fontsize=8); plt.xlabel("s"); plt.tight_layout(); plt.show()
""")

md("## 5. Save")
code("""
for seed in SEEDS:   # keep results and best weights, drop the large last checkpoints
    for p in glob.glob(f"{RUNS}/seed{seed}/fold0/last_checkpoint.pt"):
        os.remove(p)
shutil.make_archive(f"{WORK}/runs_gmdcsa24", "zip", RUNS)
print(sorted(os.listdir(WORK)))
""")

nb = dict(cells=CELLS, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                                     language_info=dict(name="python")), nbformat=4, nbformat_minor=5)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kaggle", "omnifall_02_train_gmdcsa24.ipynb")
os.makedirs(os.path.dirname(out), exist_ok=True)
for c in nb["cells"]:
    c["source"] = [l + "\n" for l in c["source"].split("\n")]
    c["source"][-1] = c["source"][-1].rstrip("\n")
json.dump(nb, open(out, "w"), indent=1)
print(out)
