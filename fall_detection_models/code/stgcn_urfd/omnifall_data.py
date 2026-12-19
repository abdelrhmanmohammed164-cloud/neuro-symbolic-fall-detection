"""
omnifall_data.py
OmniFall annotations -> the per-frame format the existing pipeline reads.

OmniFall (Schneider et al., arXiv:2505.19889) labels every video as time segments
(path, label, start, end, subject, cam, dataset), with 16 activity classes. Our models need:
    - one binary label per frame: 1 = fall or fallen, 0 = everything else
      (same meaning as URFD: falling or lying after a fall = 1; lying down on purpose = 0)
    - a fixed frame rate (TARGET_FPS), because the ST-GCN window is a number of frames
    - the official OmniFall train / validation / test split, written in the split-file format
      train.py already reads (one fold)

Nothing here downloads data. load_config() uses the `omnifall` package (labels from the Hugging
Face Hub) and is only called from the CLI; every other function is pure and tested offline.

    python omnifall_data.py --config gmdcsa24-cs --out splits/omnifall_gmdcsa24-cs.json
"""
import argparse
import csv
import hashlib
import json
import os
import re

import numpy as np

# OmniFall's 16 classes, in label-id order (omnifall._constants.ACTIVITY_LABELS)
ACTIVITY_LABELS = ["walk", "fall", "fallen", "sit_down", "sitting", "lie_down", "lying", "stand_up",
                   "standing", "other", "kneel_down", "kneeling", "squat_down", "squatting", "crawl", "jump"]
FALL_IDS = frozenset({ACTIVITY_LABELS.index("fall"), ACTIVITY_LABELS.index("fallen")})
TARGET_FPS = 30.0            # URFD rate; the 80-frame window stays about 2.7 s on every dataset
UNLABELLED = -1              # a frame no segment covers


def is_fall_class(label_id):
    if not 0 <= int(label_id) < len(ACTIVITY_LABELS):
        raise ValueError(f"{label_id!r} is not an OmniFall class id (0..{len(ACTIVITY_LABELS) - 1})")
    return int(label_id) in FALL_IDS


def sequence_name(dataset, path, cam=None):
    """Unique, file-system safe name for one video, e.g. GMDCSA24__Subject_1__Fall__01.
    `path` is the OmniFall path (relative, no extension). '/' becomes '__'."""
    rel = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(path).replace("/", "__")).strip("_")
    name = f"{dataset}__{rel}"
    if cam is not None and int(cam) >= 0 and f"cam{int(cam)}" not in name.lower():
        name += f"__cam{int(cam)}"
    return name


def target_times(duration_s, fps=TARGET_FPS):
    """Timestamps (s) of the resampled frames: 0, 1/fps, ... while < duration."""
    n = int(np.floor(duration_s * fps + 1e-9))
    return np.arange(max(n, 0)) / fps


def frame_labels(segments, times):
    """segments: iterable of (label_id, start_s, end_s) for ONE video.
    Returns int array (len(times),): 1 fall/fallen, 0 other, UNLABELLED where no segment covers t.
    A frame at time t belongs to a segment when start <= t < end. If two segments overlap,
    fall wins (a missed fall frame costs more than a false one, and overlaps are rare)."""
    times = np.asarray(times, float)
    out = np.full(len(times), UNLABELLED, np.int64)
    for lab, s, e in segments:
        m = (times >= float(s)) & (times < float(e))
        if is_fall_class(lab):
            out[m] = 1
        else:
            out[m & (out != 1)] = 0
    return out


def resample_skeleton(j, src_t, dst_t):
    """Linear resampling of a joint time series to new timestamps.
    j: (T_src, V, 3) with x, y, conf and NaN for missing joints; src_t, dst_t in seconds.
    A resampled joint is missing if either neighbouring source frame is missing (no invention).
    Confidence = the lower of the two neighbours. Returns (T_dst, V, 3)."""
    j = np.asarray(j, np.float32); src_t = np.asarray(src_t, float); dst_t = np.asarray(dst_t, float)
    if len(src_t) != len(j):
        raise ValueError("src_t and j have different lengths")
    if len(src_t) > 1 and np.any(np.diff(src_t) <= 0):
        raise ValueError("source timestamps must increase strictly")
    out = np.full((len(dst_t), j.shape[1], 3), np.nan, np.float32)
    if len(j) == 0:
        return out
    i1 = np.clip(np.searchsorted(src_t, dst_t, side="left"), 0, len(src_t) - 1)
    i0 = np.clip(i1 - 1, 0, len(src_t) - 1)
    exact = np.isclose(src_t[i1], dst_t)
    i0 = np.where(exact, i1, i0)
    span = src_t[i1] - src_t[i0]
    w = np.where(span > 0, (dst_t - src_t[i0]) / np.where(span > 0, span, 1), 0.0)
    w = np.clip(w, 0, 1)[:, None, None]
    a, b = j[i0], j[i1]
    xy = a[..., :2] * (1 - w) + b[..., :2] * w
    ok = ~np.isnan(a[..., 0]) & ~np.isnan(b[..., 0])
    inside = (dst_t >= src_t[0] - 1e-9) & (dst_t <= src_t[-1] + 1e-9)
    ok &= inside[:, None]
    out[..., :2] = np.where(ok[..., None], xy, np.nan)
    out[..., 2] = np.where(ok, np.minimum(a[..., 2], b[..., 2]), np.nan)
    return out


def group_videos(rows):
    """rows: dicts with path, label, start, end, subject, cam, dataset (one row per segment).
    Returns {name: dict(dataset, path, cam, subject, segments=[(label, start, end), ...])}."""
    vids = {}
    for r in rows:
        name = sequence_name(r["dataset"], r["path"], r.get("cam"))
        v = vids.setdefault(name, dict(dataset=r["dataset"], path=r["path"], cam=int(r.get("cam", -1)),
                                       subject=int(r.get("subject", -1)), segments=[]))
        if (v["dataset"], v["path"]) != (r["dataset"], r["path"]):
            raise ValueError(f"name collision: {name}")
        v["segments"].append((int(r["label"]), float(r["start"]), float(r["end"])))
    return vids


def build_split(split_rows, config, on_overlap="raise"):
    """split_rows: {"train": rows, "validation": rows, "test": rows} from one OmniFall config.
    Returns the split dict in the format train.py reads (mode, folds[0] with train/val/test,
    fingerprint). A video listed in two parts raises, unless on_overlap="first": then it stays only in the
    first part in the order train, val, test (so no evaluation runs on a video that is also trained on), and
    the split records every such video under "overlaps"."""
    part_names = {"train": "train", "validation": "val", "test": "test"}
    fold, owner, overlaps = {"fold": 0}, {}, []
    for hf_part, ours in part_names.items():
        names = sorted(group_videos(split_rows.get(hf_part, [])))
        keep = []
        for n in names:
            if n in owner:
                if on_overlap != "first":
                    raise ValueError(f"{n} is in both {owner[n]} and {ours}")
                overlaps.append(dict(video=n, kept_in=owner[n], removed_from=ours))
                continue
            owner[n] = ours
            keep.append(n)
        fold[ours] = keep
    split = dict(mode=f"omnifall:{config}", source="OmniFall official split (arXiv:2505.19889)",
                 n_sequences=len(owner), folds=[fold])
    if overlaps:
        split["overlaps"] = overlaps
    split["fingerprint"] = hashlib.sha256(json.dumps(
        {k: split[k] for k in ("mode", "folds")}, sort_keys=True).encode()).hexdigest()
    return split


def sequence_labels(frame_labels_by_name):
    """Video-level label: 1 if any frame is a fall frame. Used by dataset.load_sequences."""
    return {n: int(np.any(np.asarray(fl) == 1)) for n, fl in frame_labels_by_name.items()}


def write_sequence_labels_csv(path, labels):
    tmp = f"{path}.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["sequence", "label"])
        for n in sorted(labels):
            w.writerow([n, labels[n]])
    os.replace(tmp, path)


def load_config(config):
    """{"train": rows, "validation": rows, "test": rows} for an OmniFall config (needs network)."""
    import omnifall
    dd = omnifall.load(config)
    return {part: [dict(r) for r in dd[part]] for part in dd}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="OmniFall config, e.g. gmdcsa24-cs or of-sta-cs")
    p.add_argument("--out", required=True, help="split json to write")
    p.add_argument("--segments_out", default=None, help="also write every video's segments as json")
    a = p.parse_args()
    parts = load_config(a.config)
    split = build_split(parts, a.config)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(split, open(a.out, "w"), indent=1)
    if a.segments_out:
        allv = group_videos([r for rows in parts.values() for r in rows])
        json.dump(allv, open(a.segments_out, "w"))
    f = split["folds"][0]
    print(f"{a.config}: train {len(f['train'])}, val {len(f['val'])}, test {len(f['test'])} videos -> {a.out}")


if __name__ == "__main__":
    main()
