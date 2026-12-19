"""
merge_omnifall_parts.py
Round 2: one training set from several OmniFall components. Links every component's skeleton files into one
directory (names already carry the component, e.g. caucafall__..., so they cannot clash) and writes one split
whose train / val / test parts are the unions of the components' cross-subject parts.

    python merge_omnifall_parts.py --parts dirA dirB ... --out merged_dir --split_out merged_split.json

Each part directory holds <seq>.npy files, sequence_labels.csv and exactly one split_<config>.json.
A component without a val or test part (MCFD) simply adds nothing there.
"""
import argparse
import csv
import glob
import hashlib
import json
import os


def merge(parts, out, split_out):
    os.makedirs(out, exist_ok=True)
    folds = dict(train=[], val=[], test=[]); configs = []; labels = {}
    for d in parts:
        sp = glob.glob(os.path.join(d, "split_*.json"))
        assert len(sp) == 1, (d, sp)
        s = json.load(open(sp[0])); f = s["folds"][0]; configs.append(s.get("mode", os.path.basename(sp[0])))
        for k in folds:
            folds[k] += f.get(k, [])
        with open(os.path.join(d, "sequence_labels.csv")) as fh:
            for r in csv.DictReader(fh):
                assert r["sequence"] not in labels, f"duplicate sequence {r['sequence']}"
                labels[r["sequence"]] = int(r["label"])
        for p in glob.glob(os.path.join(d, "*.npy")):
            dst = os.path.join(out, os.path.basename(p))
            if not os.path.exists(dst):
                os.symlink(os.path.abspath(p), dst)
    allv = folds["train"] + folds["val"] + folds["test"]
    assert len(allv) == len(set(allv)), "a video is in two parts"
    with open(os.path.join(out, "sequence_labels.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["sequence", "label"])
        for n in sorted(labels):
            w.writerow([n, labels[n]])
    fp = hashlib.sha256(json.dumps(dict(configs=sorted(configs), folds={k: sorted(v) for k, v in folds.items()}),
                                   sort_keys=True).encode()).hexdigest()
    split = dict(mode="+".join(sorted(configs)), fingerprint=fp, folds=[folds])
    json.dump(split, open(split_out, "w"), indent=1)
    return split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parts", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split_out", required=True)
    a = p.parse_args()
    s = merge(a.parts, a.out, a.split_out)
    f = s["folds"][0]
    print(s["mode"], {k: len(v) for k, v in f.items()}, "videos ->", a.out)


if __name__ == "__main__":
    main()
