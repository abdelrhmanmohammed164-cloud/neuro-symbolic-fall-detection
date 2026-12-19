"""
kaggle_train_round2.py
Round 2 neural stream on Kaggle (GPU T4 x2): merge every attached OmniFall component (skeleton folders with a
split_*-cs.json and sequence_labels.csv), train the pre-registered candidates N1 and N2 with 3 seeds each (one job
queue per GPU, test parts never loaded: train.py --no_test), then score each candidate's mean-of-3 on the merged
validation part: frame level and segment level ("fall or fallen" F1, one decision per annotated segment, majority
of frames). Protocol: reports/omnifall/PREREGISTRATION_round2.md.

    python scripts/kaggle_train_round2.py
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

WORK = "/kaggle/working"
TMP = "/kaggle/temp"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(REPO, "fall_detection_models", "code", "stgcn_urfd")
COMMON = ["--no_test", "--select", "val_mcc", "--norm_mode", "window_center", "--windows_per_seq", "8"]
CANDIDATES = {"N1": [], "N2": ["--optimizer", "adamw", "--lr", "1e-3", "--weight_decay", "1e-2"]}
SEEDS = [42, 43, 44]


def find_parts():
    dirs = []
    for sp in sorted(glob.glob("/kaggle/input/**/split_*-cs.json", recursive=True)):
        d = os.path.dirname(sp)
        if os.path.exists(os.path.join(d, "sequence_labels.csv")) and glob.glob(os.path.join(d, "*_frame_labels.npy")):
            dirs.append(d)
    return sorted(set(dirs))


def run_queue(jobs, n_gpu, data, split, runs, extra=()):
    lock = threading.Lock(); queue = list(jobs); failed = []

    def worker(g):
        while True:
            with lock:
                if not queue:
                    return
                cand, seed = queue.pop(0)
            out = f"{runs}/{cand}/seed{seed}"
            cmd = [sys.executable, "-u", "train.py", "--data_dir", data, "--split_file", split, "--out_dir", out,
                   "--seed", str(seed), "--device", "cpu" if extra else "cuda", *COMMON, *CANDIDATES[cand], *extra]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1")
            t = time.time()
            with open(f"{WORK}/train_{cand}_seed{seed}.log", "w") as fh:
                rc = subprocess.run(cmd, cwd=CODE, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
            tail = open(f"{WORK}/train_{cand}_seed{seed}.log").read().strip().splitlines()[-2:]
            print(f"[gpu {g}] {cand} seed {seed}: exit {rc} after {(time.time() - t) / 60:.0f} min |", *tail,
                  flush=True)
            if rc:
                failed.append((cand, seed))

    th = [threading.Thread(target=worker, args=(g,)) for g in range(n_gpu)]
    [t.start() for t in th]; [t.join() for t in th]
    assert not failed, f"failed runs: {failed}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", nargs="*", default=list(CANDIDATES))
    ap.add_argument("--smoke", action="store_true", help="local test: CPU, 1 epoch")
    a = ap.parse_args()
    t0 = time.time()
    sys.path.insert(0, CODE); os.chdir(CODE)
    subprocess.run([sys.executable, "tests_omnifall.py"], check=True)
    import pandas as pd
    import torch
    from evaluate_segments_omnifall import binary
    from merge_omnifall_parts import merge
    from omnifall_data import ACTIVITY_LABELS
    n_gpu = torch.cuda.device_count()
    assert n_gpu >= 1 or a.smoke, "no GPU"
    n_gpu = max(n_gpu, 1)
    parts = find_parts()
    print("components:", [os.path.basename(os.path.dirname(p)) + "/" + os.path.basename(p) for p in parts], flush=True)
    data, split_file, runs = f"{TMP}/merged", f"{WORK}/split_round2.json", f"{WORK}/runs_round2"
    split = merge(parts, data, split_file)
    f = split["folds"][0]
    print(split["mode"], {k: len(f[k]) for k in ("train", "val", "test")}, "videos", flush=True)
    segs = {}
    for d in parts:
        for sj in glob.glob(os.path.join(d, "segments_*.json")):
            segs.update(json.load(open(sj)))

    jobs = [(c, s) for c in a.candidates for s in SEEDS]
    run_queue(jobs, n_gpu, data, split_file, runs,
              extra=["--epochs", "1", "--batch_size", "32"] if a.smoke else [])
    print(f"training done after {(time.time() - t0) / 60:.0f} min", flush=True)

    def frame_metrics(y, p):
        y, p = np.asarray(y, bool), np.asarray(p, bool)
        tp, fp, fn, tn = int((p & y).sum()), int((p & ~y).sum()), int((~p & y).sum()), int((~p & ~y).sum())
        d = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        return dict(TP=tp, FP=fp, FN=fn, TN=tn, F1=round(2 * tp / (2 * tp + fp + fn), 3) if tp else 0.0,
                    MCC=round((tp * tn - fp * fn) / d, 3) if d else 0.0)

    rows = []
    for c in a.candidates:
        fr = []
        for s in SEEDS:
            r = json.load(open(f"{runs}/{c}/seed{s}/fold0/val_result.json"))
            assert r["test_evaluated"] is False
            x = pd.DataFrame(r["frames"]); x["seed"] = s; fr.append(x)
        F = pd.concat(fr)
        ens = F.groupby(["sequence", "frame"]).agg(label=("label", "first"), prob=("prob", "mean")).reset_index()
        ens.to_csv(f"{WORK}/val_frames_{c}.csv", index=False)
        alarm = ens.prob >= 0.5
        seg_y, seg_p, comp = [], [], []
        for n, g in ens.groupby("sequence"):
            t = np.load(os.path.join(data, f"{n}_timestamps.npy")) / 1000.0
            al = np.zeros(len(t), bool); al[g.frame.to_numpy() - 1] = g.prob.to_numpy() >= 0.5
            for lab, s0, e0 in segs[n]["segments"]:
                m = (t >= s0) & (t < e0)
                if m.any():
                    seg_y.append(ACTIVITY_LABELS[int(lab)] in ("fall", "fallen")); seg_p.append(al[m].mean() >= 0.5)
                    comp.append(segs[n].get("dataset", n.split("__")[0]))
        row = dict(candidate=c, **{f"frame_{k}": v for k, v in frame_metrics(ens.label == 1, alarm).items()},
                   **{f"seg_{k}": v for k, v in binary(seg_y, seg_p).items()}, segments=len(seg_y))
        rows.append(row)
        for ds in sorted(set(comp)):
            idx = [i for i, cc in enumerate(comp) if cc == ds]
            rows.append(dict(candidate=f"{c} [{ds}]", **{f"seg_{k}": v for k, v in
                             binary([seg_y[i] for i in idx], [seg_p[i] for i in idx]).items()}, segments=len(idx)))
    R = pd.DataFrame(rows); R.to_csv(f"{WORK}/val_round2_neural.csv", index=False)
    pd.set_option("display.width", 250)
    print("\nVALIDATION (merged val parts), neural candidates, mean of 3 seeds:\n" + R.to_string(index=False), flush=True)
    for c in a.candidates:
        for s in SEEDS:
            p = f"{runs}/{c}/seed{s}/fold0/last_checkpoint.pt"
            if os.path.exists(p):
                os.remove(p)
    shutil.make_archive(f"{WORK}/runs_round2", "zip", runs)
    print(f"done in {(time.time() - t0) / 60:.0f} min:", sorted(os.listdir(WORK)), flush=True)


if __name__ == "__main__":
    main()
