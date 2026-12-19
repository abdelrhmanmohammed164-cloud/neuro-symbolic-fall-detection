"""
evaluate_segments_omnifall.py
Scores the step 4 test predictions the way OmniFall reports GMDCSA-24 (paper Table 3, cross-subject test =
subject 4): one decision per annotated segment, binary "Fall or Fallen" sensitivity / specificity / F1, plus the
sensitivity on fall segments and on fallen segments.

Segment decision (fixed before looking at any segment score): the segment is "fall or fallen" when at least half
of its frames are alarms (majority). "any alarm frame in the segment" is reported as a second, stated rule.
No model, threshold or rule is changed here; the test predictions are the step 4 ones.

Inputs: step 1 npy dir, step 3 heights, segments/split json, step 4 test_frames_neural.csv, step 3 summary.json.
Outputs (--out_dir): segments_test.csv (one row per segment), segment_metrics.csv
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
from evaluate_symbolic_omnifall import load  # noqa: E402
from omnifall_data import ACTIVITY_LABELS  # noqa: E402

FALL, FALLEN = ACTIVITY_LABELS.index("fall"), ACTIVITY_LABELS.index("fallen")


def binary(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp, fp, fn, tn = int((p & y).sum()), int((p & ~y).sum()), int((~p & y).sum()), int((~p & ~y).sum())
    se = tp / (tp + fn) if tp + fn else float("nan"); sp = tn / (tn + fp) if tn + fp else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, Se=round(100 * se, 1), Sp=round(100 * sp, 1), F1=round(100 * f1, 1))


def main(argv=None):
    p = argparse.ArgumentParser()
    for k in ("npy_dir", "heights_dir", "segments", "split", "neural_csv", "val_summary", "out_dir"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--final_config", default=os.path.join(HERE, "..", "..", "..", "reports", "symbolic_v3_precision",
                                                          "final_config.json"))
    a = p.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    segs = json.load(open(a.segments)); fold = json.load(open(a.split))["folds"][0]
    train = load(fold["train"], a, segs)
    refit, _ = V.fit(list(train.values()), "D", 0.3)
    want = json.load(open(a.val_summary))["configs"]["refit D(delta=0.3)"]
    assert all(refit.config()[k] == want[k] if k == "variant" else abs(refit.config()[k] - want[k]) < 1e-6
               for k in want), (refit.config(), want)
    primary = V.V3Improved(**json.load(open(a.final_config))["0"])
    test = load(fold["test"], a, segs)
    assert len(test) == len(fold["test"])
    nf = pd.read_csv(a.neural_csv)

    rows = []
    for n, vd in sorted(test.items()):
        pr = np.zeros(len(vd.y)); g = nf[nf.sequence == n]
        assert len(g), n
        pr[g.frame.to_numpy() - 1] = g.prob.to_numpy()
        nn = pr >= 0.5; sp = primary.predict(vd).astype(bool); sd = refit.predict(vd).astype(bool)
        alarms = {"neural": nn, "symbolic": sp, "fusion": nn & sd}
        t = np.load(os.path.join(a.npy_dir, f"{n}_timestamps.npy")) / 1000.0
        for k, (lab, s, e) in enumerate(segs[n]["segments"]):
            m = (t >= s) & (t < e)
            r = dict(sequence=n, segment=k, cls=ACTIVITY_LABELS[int(lab)], start=s, end=e, frames=int(m.sum()))
            for name, al in alarms.items():
                r[f"{name}_frac"] = round(float(al[m].mean()), 3) if m.any() else float("nan")
            rows.append(r)
    S = pd.DataFrame(rows); S.to_csv(os.path.join(a.out_dir, "segments_test.csv"), index=False)
    empty = S[S.frames == 0]
    S = S[S.frames > 0]
    pos = S.cls.isin(["fall", "fallen"])
    print(f"test segments: {len(S)} with frames ({int(pos.sum())} fall or fallen: {int((S.cls == 'fall').sum())} "
          f"fall, {int((S.cls == 'fallen').sum())} fallen; {int((~pos).sum())} other)"
          + (f"; {len(empty)} segments without frames skipped" if len(empty) else ""))
    print("classes:", S.cls.value_counts().to_dict())

    out = []
    for rule, f in (("majority of frames", lambda x: x >= 0.5), ("any frame", lambda x: x > 0)):
        for name in ("neural", "symbolic", "fusion"):
            pred = f(S[f"{name}_frac"].to_numpy())
            fu = binary(pos, pred)
            out.append(dict(rule=rule, model=name,
                            fall_Se=round(100 * pred[(S.cls == "fall").to_numpy()].mean(), 1),
                            fallen_Se=round(100 * pred[(S.cls == "fallen").to_numpy()].mean(), 1),
                            **{f"FallUFallen_{k}": v for k, v in fu.items()}))
    M = pd.DataFrame(out); M.to_csv(os.path.join(a.out_dir, "segment_metrics.csv"), index=False)
    pd.set_option("display.width", 250)
    print("\nSEGMENT LEVEL, test subject 4 (OmniFall Table 3 style, percent):")
    print(M.to_string(index=False))
    print("\nwritten:", sorted(os.listdir(a.out_dir)))


if __name__ == "__main__":
    main()
