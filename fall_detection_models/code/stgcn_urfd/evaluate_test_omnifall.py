"""
evaluate_test_omnifall.py
One evaluation on the OmniFall test subject of the models fixed on validation
(reports/omnifall/PREREGISTRATION_symbolic.md):
  - neural: mean of the 3 ST-GCN seeds (best checkpoint by validation MCC, temperature from validation)
  - symbolic, primary: URFD fold-0 D, not refitted
  - fusion chosen on validation: neural AND refit D (delta 0.30), thresholds refitted on the training subjects
  - refit D alone, as the symbolic part of the fusion (descriptive)
Nothing here is tuned. Before the test part is read, two checks must pass: the checkpoints reproduce the stored
validation probabilities, and the refit on the training subjects gives the same thresholds as in step 3.

Inputs
  --npy_dir       step 1 output (skeletons, frame labels, timestamps, sequence_labels.csv)
  --runs_dir      step 2 runs (seed*/fold0/best_checkpoint.pt and val_result.json)
  --heights_dir   step 3 heights (<seq>_height.npz)
  --segments, --split   step 1 json files
  --val_summary   step 3 summary.json (refit thresholds chosen on train)
  --final_config  URFD thresholds
Outputs (--out_dir): test_results.csv, test_video_predictions.csv, test_frames_neural.csv, test_summary.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import symbolic_v3_improved as V  # noqa: E402
from dataset import EvalWindows, load_sequences  # noqa: E402
from evaluate_symbolic_omnifall import both_levels, load  # noqa: E402
from model import TwoStreamSTGCN  # noqa: E402
from train import predict  # noqa: E402

FUSION = "neural AND refit D(delta=0.3)"


def seed_runs(runs_dir):
    runs = sorted(glob.glob(os.path.join(runs_dir, "**", "fold0", "best_checkpoint.pt"), recursive=True))
    assert runs, f"no best_checkpoint.pt under {runs_dir}"
    return [os.path.dirname(r) for r in runs]


def frame_probs(model, seqs, cfg, temp, device):
    ds = EvalWindows(seqs, cfg["window"], stride=1, min_pos=cfg["min_pos"], norm_mode=cfg["norm_mode"],
                     pad_side=cfg.get("pad_side", "right"))
    lg, y, si, en = predict(model, ds, device)
    p = torch.sigmoid(torch.tensor(lg / temp)).numpy()
    return pd.DataFrame(dict(sequence=[seqs[s]["name"] for s in si], frame=en.astype(int) + 1,
                             label=y.astype(int), prob=p))


def neural(a, seqs_by, fold, device):
    test = [seqs_by[n] for n in fold["test"]]; val = [seqs_by[n] for n in fold["val"]]
    per_seed, info = [], []
    for d in seed_runs(a.runs_dir):
        ck = torch.load(os.path.join(d, "best_checkpoint.pt"), map_location="cpu", weights_only=False)
        vr = json.load(open(os.path.join(d, "val_result.json")))
        assert vr["test_evaluated"] is False and ck["best_epoch"] == vr["best_epoch"], d
        cfg = ck["config"]
        model = TwoStreamSTGCN(use_conf=cfg["use_conf"]).to(device)
        model.load_state_dict(ck["model"]); model.eval()
        # check 1: the loaded weights give the validation probabilities stored in step 2
        got = frame_probs(model, val, cfg, vr["temperature"], device)
        ref = pd.DataFrame(vr["frames"])
        m = ref.merge(got, on=["sequence", "frame"], suffixes=("_ref", "_now"))
        assert len(m) == len(ref) == len(got), (d, len(ref), len(got), len(m))
        assert (m.label_ref == m.label_now).all(), d
        err = float(np.abs(m.prob_ref - m.prob_now).max())
        assert err < 1e-3, f"{d}: validation probabilities not reproduced (max diff {err:.2e})"
        f = frame_probs(model, test, cfg, vr["temperature"], device); f["seed"] = cfg["seed"]
        per_seed.append(f)
        info.append(dict(run=os.path.relpath(d, a.runs_dir), seed=cfg["seed"], best_epoch=ck["best_epoch"],
                         temperature=round(vr["temperature"], 4), val_repro_max_diff=err))
        print(f"seed {cfg['seed']}: best epoch {ck['best_epoch']}, T {vr['temperature']:.3f}, "
              f"validation reproduced (max diff {err:.1e}), {len(f)} test frames", flush=True)
    F = pd.concat(per_seed)
    ens = F.groupby(["sequence", "frame"]).agg(label=("label", "first"), prob=("prob", "mean"),
                                               n=("prob", "size")).reset_index()
    assert (ens.n == len(per_seed)).all()
    return ens.drop(columns="n"), F, info


def main(argv=None):
    p = argparse.ArgumentParser()
    for k in ("npy_dir", "runs_dir", "heights_dir", "segments", "split", "val_summary", "out_dir"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--final_config", default=os.path.join(HERE, "..", "..", "..", "reports", "symbolic_v3_precision",
                                                          "final_config.json"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    segs = json.load(open(a.segments)); fold = json.load(open(a.split))["folds"][0]

    # check 2 (train only): the refit gives the thresholds used for the validation choice
    train = load(fold["train"], a, segs)
    assert len(train) == len(fold["train"]), "heights missing for training videos"
    refit, s = V.fit(list(train.values()), "D", 0.3)
    want = json.load(open(a.val_summary))["configs"]["refit D(delta=0.3)"]
    assert all(abs(float(refit.config()[k]) - float(want[k])) < 1e-6 if k != "variant" else refit.config()[k] == want[k]
               for k in want), (refit.config(), want)
    primary = V.V3Improved(**json.load(open(a.final_config))["0"])
    print("refit D on train:", refit.config(), f"(train MCC {s:.3f}) = step 3 thresholds")
    print("primary symbolic (URFD fold-0 D, fixed):", primary.config())

    names = set(fold["val"]) | set(fold["test"])
    seqs_by = {q["name"]: q for q in load_sequences(a.npy_dir, names=names)}
    assert all(n in seqs_by for n in names)
    ens, per_seed, info = neural(a, seqs_by, fold, a.device)

    # ---- from here on the test subject is read, once ----
    test = load(fold["test"], a, segs)
    assert len(test) == len(fold["test"]), "heights missing for test videos"
    subj = sorted({n.split("__")[1] for n in test}); print("test:", subj, len(test), "videos")
    nn_alarm = {}
    for n in test:
        pr = np.zeros(len(test[n].y)); g = ens[ens.sequence == n]
        pr[g.frame.to_numpy() - 1] = g.prob.to_numpy()
        assert (g.label.to_numpy() == test[n].y[g.frame.to_numpy() - 1]).all(), n
        nn_alarm[n] = (pr >= 0.5).astype(int)
    sym_p = {n: primary.predict(vd) for n, vd in test.items()}
    sym_d = {n: refit.predict(vd) for n, vd in test.items()}
    preds = {"neural (mean of 3)": nn_alarm, "symbolic URFD fold-0 D (fixed)": sym_p,
             FUSION: {n: nn_alarm[n] & sym_d[n] for n in test},
             "refit D(delta=0.3) alone (part of the fusion)": sym_d}
    rows = []
    for name, pr in preds.items():
        rows += both_levels(name, {n: (test[n].y, pr[n]) for n in test})
    for seed, g in per_seed.groupby("seed"):     # descriptive: spread of the single seeds
        pr = {}
        for n in test:
            x = np.zeros(len(test[n].y)); h = g[g.sequence == n]; x[h.frame.to_numpy() - 1] = h.prob.to_numpy()
            pr[n] = (x >= 0.5).astype(int)
        rows += both_levels(f"neural seed {seed}", {n: (test[n].y, pr[n]) for n in test})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out_dir, "test_results.csv"), index=False)
    vid = pd.DataFrame([dict(sequence=n, label=int(test[n].y.max()), neural=int(nn_alarm[n].max()),
                             symbolic_fixed_D=int(sym_p[n].max()), refit_D=int(sym_d[n].max()),
                             fusion=int((nn_alarm[n] & sym_d[n]).max()),
                             neural_max_prob=round(float(ens[ens.sequence == n].prob.max()), 3)) for n in sorted(test)])
    vid.to_csv(os.path.join(a.out_dir, "test_video_predictions.csv"), index=False)
    ens.to_csv(os.path.join(a.out_dir, "test_frames_neural.csv"), index=False)
    json.dump(dict(test_subjects=subj, videos=len(test), fall_videos=int(vid.label.sum()), seeds=info,
                   primary_symbolic=primary.config(), refit_D=refit.config(), fusion=FUSION,
                   results=R.to_dict("records")), open(os.path.join(a.out_dir, "test_summary.json"), "w"),
              indent=1, default=str)
    print(f"\nTEST, {', '.join(subj)} ({len(test)} videos, {int(vid.label.sum())} with a fall):")
    print(R.to_string(index=False))
    wrong = vid[(vid[["neural", "symbolic_fixed_D", "fusion"]].ne(vid.label, axis=0)).any(axis=1)]
    print("\nvideos where at least one of the three models is wrong:")
    print(wrong.to_string(index=False) if len(wrong) else "-")
    print("\nwritten:", sorted(os.listdir(a.out_dir)))


if __name__ == "__main__":
    main()
