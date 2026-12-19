"""
evaluate_symbolic_omnifall.py
Symbolic V3 (improved) on OmniFall with monocular neck heights, and its fusion with the neural ensemble.
Protocol: reports/omnifall/PREREGISTRATION_symbolic.md. Validation only: the test part of the split is never read.

Inputs
  --npy_dir      step 1 output (frame labels, timestamps)
  --heights_dir  monocular_neck_height.py output (<seq>_height.npz)
  --segments     segments_<cfg>.json (OmniFall classes per segment, for the height sanity check)
  --split        split_<cfg>.json (train / val / test names)
  --neural_csv   step 2 val_frames_ensemble_<cfg>.csv (sequence, frame, label, prob), optional
  --final_config reports/symbolic_v3_precision/final_config.json (URFD thresholds)
Outputs (--out_dir): heights_by_class.csv, symbolic_val.csv, fusion_val.csv, val_video_predictions.csv, summary.json
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import symbolic_v3_improved as V  # noqa: E402
from omnifall_data import ACTIVITY_LABELS  # noqa: E402

GATE_WINDOW = 90           # 3 s: the neck must have been low in the last 3 s for the gated fusion
GATE_HEIGHT = 0.60         # V3's FLOOR_CAP
FALLEN = ACTIVITY_LABELS.index("fallen")
DISPUTED = "GMDCSA24__Subject_2__Fall__03__cam1"   # OmniFall: lying on a bed; source dataset: a fall


def frame_classes(segments, times):
    """OmniFall class per frame (-1 = no segment). Later segments overwrite earlier ones."""
    out = np.full(len(times), -1, int)
    for lab, s, e in segments:
        out[(times >= s) & (times < e)] = int(lab)
    return out


def counts(y, p):
    y, p = np.asarray(y).astype(int), np.asarray(p).astype(int)
    return dict(TP=int(((p == 1) & (y == 1)).sum()), FP=int(((p == 1) & (y == 0)).sum()),
                FN=int(((p == 0) & (y == 1)).sum()), TN=int(((p == 0) & (y == 0)).sum()))


def metrics(y, p):
    c = counts(y, p); tp, fp, fn, tn = c["TP"], c["FP"], c["FN"], c["TN"]
    return dict(**c, precision=round(tp / (tp + fp), 3) if tp + fp else float("nan"),
                recall=round(tp / (tp + fn), 3) if tp + fn else float("nan"),
                specificity=round(tn / (tn + fp), 3) if tn + fp else float("nan"),
                F1=round(2 * tp / (2 * tp + fp + fn), 3) if tp else 0.0, MCC=round(V.mcc_counts(tp, fp, fn, tn), 3))


def both_levels(name, per_video):
    """per_video: {seq: (y_frames, p_frames)} -> two metric rows (frame, video)."""
    yf = np.concatenate([y for y, _ in per_video.values()]); pf = np.concatenate([p for _, p in per_video.values()])
    yv = [int(np.any(y == 1)) for y, _ in per_video.values()]; pv = [int(np.any(p == 1)) for _, p in per_video.values()]
    rows = [dict(model=name, level="frame", **metrics(yf, pf)), dict(model=name, level="video", **metrics(yv, pv))]
    if DISPUTED in per_video:                     # labels unchanged; this row only shows the video's effect
        keep = [n for n in per_video if n != DISPUTED]
        rows.append(dict(model=name, level=f"video without {DISPUTED.split('__', 1)[1]}",
                         **metrics([int(np.any(per_video[n][0] == 1)) for n in keep],
                                   [int(np.any(per_video[n][1] == 1)) for n in keep])))
    return rows


def load(names, a, segs):
    vids = {}
    for n in names:
        hp = os.path.join(a.heights_dir, f"{n}_height.npz")
        if not os.path.exists(hp):
            continue
        z = np.load(hp, allow_pickle=True)
        y = np.load(os.path.join(a.npy_dir, f"{n}_frame_labels.npy"))
        t = np.load(os.path.join(a.npy_dir, f"{n}_timestamps.npy")) / 1000.0
        cls = frame_classes(segs[n]["segments"], t)
        h = z["height_m"].astype(float)
        assert len(h) == len(y) == len(cls), n
        vd = V.Video(h, y, lying=cls == FALLEN)
        vd.name, vd.cls, vd.rms = n, cls, float(z["floor_rms_m"])
        vids[n] = vd
    return vids


def main(argv=None):
    p = argparse.ArgumentParser()
    for k in ("npy_dir", "heights_dir", "segments", "split", "out_dir"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--neural_csv", default=None)
    p.add_argument("--final_config", default=os.path.join(HERE, "..", "..", "..", "reports", "symbolic_v3_precision",
                                                          "final_config.json"))
    a = p.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    segs = json.load(open(a.segments)); fold = json.load(open(a.split))["folds"][0]
    train = load(fold["train"], a, segs); val = load(fold["val"], a, segs)       # fold["test"] is never read
    print(f"heights: train {len(train)}/{len(fold['train'])} videos, val {len(val)}/{len(fold['val'])}")

    # 1. sanity: neck height per OmniFall class
    rows = []
    for part, vids in (("train", train), ("val", val)):
        h = np.concatenate([vd.h for vd in vids.values()]); c = np.concatenate([vd.cls for vd in vids.values()])
        for k in sorted(set(c.tolist())):
            m = (c == k) & np.isfinite(h)
            if m.sum() < 30:
                continue
            q = np.percentile(h[m], [10, 50, 90])
            rows.append(dict(part=part, cls=ACTIVITY_LABELS[k] if k >= 0 else "(none)", frames=int(m.sum()),
                             p10=round(q[0], 2), median=round(q[1], 2), p90=round(q[2], 2)))
    H = pd.DataFrame(rows); H.to_csv(os.path.join(a.out_dir, "heights_by_class.csv"), index=False)
    print("\nNeck height above the floor (m) per OmniFall class:\n" + H.to_string(index=False))
    valid = np.mean([np.isfinite(vd.h).mean() for vd in {**train, **val}.values()])
    rms = np.median([vd.rms for vd in {**train, **val}.values()])
    tr = H[H.part == "train"].set_index("cls")["median"]
    sane = dict(valid_frames=round(float(valid), 3), floor_rms_cm_median=round(float(rms) * 100, 2),
                standing_median=float(tr.get("standing", np.nan)), walk_median=float(tr.get("walk", np.nan)),
                fallen_median=float(tr.get("fallen", np.nan)), lying_median=float(tr.get("lying", np.nan)))
    upright = np.nanmedian([sane["standing_median"], sane["walk_median"]])
    down = np.nanmedian([sane["fallen_median"], sane["lying_median"]])
    sane["passes"] = bool(1.0 <= upright <= 1.8 and down <= 0.6 and upright - down >= 0.6)
    print("\nsanity (pre-registered: upright median 1.0-1.8 m, down median <= 0.6 m, gap >= 0.6 m):", sane)

    # 2. symbolic on validation
    cfgs = json.load(open(a.final_config))
    models = {"URFD fold-0 D (fixed)": V.V3Improved(**cfgs["0"]), "URFD fold-1 C (fixed)": V.V3Improved(**cfgs["1"])}
    for var, d in (("A", 0.0), ("B", 0.0), ("C", 0.3), ("D", 0.3)):
        m, s = V.fit(list(train.values()), var, d)
        models[f"refit {var}" + (f"(delta={d})" if d else "")] = m
        print(f"refit on train {var}: {m.config()} (train MCC {s:.3f})")
    sym_rows, sym_pred = [], {}
    for name, m in models.items():
        pv = {n: (vd.y, m.predict(vd)) for n, vd in val.items()}
        sym_pred[name] = {n: pp for n, (_, pp) in pv.items()}
        sym_rows += both_levels(name, pv)
    S = pd.DataFrame(sym_rows); S.to_csv(os.path.join(a.out_dir, "symbolic_val.csv"), index=False)
    print("\nSYMBOLIC, validation:\n" + S.to_string(index=False))

    summary = dict(sanity=sane, configs={k: m.config() for k, m in models.items()})
    # 3. fusion with the neural ensemble (validation)
    if a.neural_csv and os.path.exists(a.neural_csv):
        nf = pd.read_csv(a.neural_csv)
        neural = {}
        for n, g in nf.groupby("sequence"):
            if n not in val:
                continue
            pr = np.zeros(len(val[n].y)); idx = g["frame"].to_numpy() - 1
            pr[idx] = g["prob"].to_numpy(); neural[n] = (pr >= 0.5).astype(int)
        common = sorted(set(neural) & set(val))
        fus_rows = both_levels("neural (mean of 3)", {n: (val[n].y, neural[n]) for n in common})
        vid_rows = []
        for name in models:
            s = {n: sym_pred[name][n] for n in common}
            low = {n: V.trailing_max((val[n].hn < GATE_HEIGHT).astype(float), GATE_WINDOW) > 0 for n in common}
            for rule, f in (("OR", lambda nn, ss, ll: nn | ss), ("AND", lambda nn, ss, ll: nn & ss),
                            ("neural gated by low neck (3 s)", lambda nn, ss, ll: nn & ll)):
                if rule.startswith("neural gated") and name != list(models)[0]:
                    continue                                  # the gate does not depend on the symbolic model
                lab = "neural gated by low neck (3 s)" if rule.startswith("neural gated") else f"neural {rule} {name}"
                pv = {n: (val[n].y, f(neural[n], s[n], low[n]).astype(int)) for n in common}
                fus_rows += both_levels(lab, pv)
                vid_rows += [dict(model=lab, sequence=n, label=int(np.any(val[n].y == 1)), alarm=int(np.any(pp == 1)))
                             for n, (_, pp) in pv.items()]
        F = pd.DataFrame(fus_rows); F.to_csv(os.path.join(a.out_dir, "fusion_val.csv"), index=False)
        pd.DataFrame(vid_rows).to_csv(os.path.join(a.out_dir, "val_video_predictions.csv"), index=False)
        print("\nFUSION, validation:\n" + F.to_string(index=False))
        fv = F[F.level == "video"].sort_values(["MCC"], ascending=False)
        summary["best_video_mcc_on_val"] = fv.head(5)[["model", "MCC", "recall", "specificity"]].to_dict("records")
    json.dump(summary, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=1, default=str)
    print("\nwritten:", sorted(os.listdir(a.out_dir)))


if __name__ == "__main__":
    main()
