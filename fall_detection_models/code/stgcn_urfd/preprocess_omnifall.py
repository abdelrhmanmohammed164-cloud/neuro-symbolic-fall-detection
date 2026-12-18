"""
preprocess_omnifall.py
OmniFall videos -> skeleton files in the same format as URFD, so dataset.py / train.py / the
ensemble run on them unchanged.

Per video:
  1. decode the mp4 at its own frame rate, RTMO-l on every frame, keep one person (pick_person)
  2. COCO-17 -> 14 joints, confidence < 0.3 -> missing, gaps <= 5 frames filled, 5-frame mean
     (clean_joints, exactly as for URFD, at the video's own frame rate)
  3. resample the skeleton to TARGET_FPS (30) by linear interpolation in time
     (a joint is missing if either neighbouring source frame is missing)
  4. per-frame labels at the resampled times from the OmniFall segments (fall/fallen = 1)
  5. x/W, y/H -> <seq>.npy (3, T, 14, 1), plus labels, raw keypoints and timestamps

Outputs in --out_dir (written atomically; meta last, so a video with a meta file is complete):
    <seq>.npy, <seq>_frame_labels.npy, <seq>_raw_coco17.npy, <seq>_timestamps.npy, <seq>_meta.json
    sequence_labels.csv  (video label = any fall frame; read by dataset.load_sequences)

Videos are found at {video_root}/{dataset}/video/{path}.mp4 (the layout `omnifall prepare` makes).
Run it in parts with --shard i/n (e.g. one Kaggle session per part); finished videos are skipped.

    python preprocess_omnifall.py --segments segments.json --video_root /kaggle/working/omnifall \
        --out_dir processed_data/omnifall_npy --rtmo rtmo-l.onnx --device cuda
"""
import argparse
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np

from graph import coco17_to_urfd14
from omnifall_data import TARGET_FPS, UNLABELLED, frame_labels, resample_skeleton, \
    sequence_labels, write_sequence_labels_csv
from preprocess_sequence import CONF_THR, MAX_GAP, SMOOTH, clean_joints, pick_person

CODE_VERSION = "omnifall-preprocess-v1"
MIN_COVERAGE = 0.5        # fewer labelled frames than this -> video reported and skipped


def config_fp(a):
    cfg = dict(code=CODE_VERSION, fps=TARGET_FPS, det_thr=a.det_thr, conf=CONF_THR, gap=MAX_GAP,
               smooth=SMOOTH, rtmo=os.path.basename(a.rtmo))
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def video_path(root, info):
    return os.path.join(root, info["dataset"], "video", f"{info['path']}.mp4")


def read_video(path):
    """Yields (frame_bgr, t_container_s, fps, frame_index / fps). Many phone/laptop videos have a
    variable frame rate (GMDCSA-24: gaps of 32 to 112 ms), so the container timestamp is the
    real time of the frame; index / fps is the fallback when the container times are unusable."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if not 1.0 < fps < 241.0:
        cap.release()
        raise IOError(f"{path}: invalid frame rate {fps}")
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        yield img, cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, fps, i / fps
        i += 1
    cap.release()


def usable_times(ts):
    """Container timestamps are used when they start near 0 and increase strictly."""
    ts = np.asarray(ts, float)
    return len(ts) > 0 and np.all(np.isfinite(ts)) and abs(ts[0]) < 0.5 and (len(ts) < 2 or np.all(np.diff(ts) > 0))


class Pose:
    def __init__(self, rtmo_path, device, det_thr):
        from rtmlib import RTMO
        self.model, self.device = None, device
        for dev in ([device, "cpu"] if device != "cpu" else ["cpu"]):
            try:
                m = RTMO(rtmo_path, score_thr=det_thr, backend="onnxruntime", device=dev)
                m(np.zeros((480, 640, 3), np.uint8))
                sess = getattr(m, "session", None)
                providers = sess.get_providers() if sess is not None else []
                if dev == "cuda" and providers and "CUDAExecutionProvider" not in providers:
                    dev = "cpu"                         # onnxruntime fell back silently
                self.model, self.device = m, dev
                print(f"RTMO running on {dev} (providers: {providers or 'unknown'})", flush=True)
                break
            except Exception as e:                      # e.g. no CUDA provider
                print(f"RTMO on {dev} failed ({type(e).__name__}: {e})")
        if self.model is None:
            raise RuntimeError("RTMO could not be loaded")

    def video(self, path):
        raws, ts, ts_idx, prev, hw, fps = [], [], [], None, None, None
        for img, t, fps, t_idx in read_video(path):
            hw = img.shape[:2]
            k, s = self.model(img)
            k, s = np.asarray(k), np.asarray(s)
            kp = np.full((17, 3), np.nan, np.float32)
            i = pick_person(k, s, prev) if k.size else None
            if i is not None:
                kp[:, :2], kp[:, 2] = k[i], s[i]
                prev = (k[i, 5] + k[i, 6]) / 2
            raws.append(kp); ts.append(t); ts_idx.append(t_idx)
        if not raws:
            raise IOError(f"{path}: no frames decoded")
        ts = np.asarray(ts)
        if not usable_times(ts):
            ts = np.asarray(ts_idx)
        return np.stack(raws), ts, hw, fps


def process(name, info, pose, a, cfg):
    raw, src_t, (H, W), src_fps = pose.video(video_path(a.video_root, info))
    # resampled frames run from 0 up to the last decoded frame (never past it: no invented frames)
    dst_t = np.arange(int(np.floor(src_t[-1] * TARGET_FPS + 1e-9)) + 1) / TARGET_FPS
    j14 = clean_joints(coco17_to_urfd14(np.nan_to_num(raw, nan=0.0)))
    j14 = resample_skeleton(j14, src_t, dst_t)
    raw_rs = resample_skeleton(raw, src_t, dst_t)
    fl = frame_labels(info["segments"], dst_t)
    coverage = float(np.mean(fl != UNLABELLED)) if len(fl) else 0.0
    miss = np.isnan(j14[..., 0])
    x = np.zeros((3, len(dst_t), 14, 1), np.float32)
    x[0, ..., 0] = np.where(miss, 0, j14[..., 0] / W)
    x[1, ..., 0] = np.where(miss, 0, j14[..., 1] / H)
    x[2, ..., 0] = np.where(miss, 0, j14[..., 2])
    meta = dict(name=name, dataset=info["dataset"], path=info["path"], cam=info["cam"], subject=info["subject"],
                src_fps=src_fps, src_frames=len(src_t), src_last_t=float(src_t[-1]), target_fps=TARGET_FPS, frames=len(dst_t), img_hw=[H, W],
                label_coverage=coverage, fall_frames=int((fl == 1).sum()),
                person_frames=int((~np.isnan(raw[:, 0, 0])).sum()), config_fp=cfg, code_version=CODE_VERSION,
                pose_device=pose.device)
    files = {f"{name}.npy": x, f"{name}_frame_labels.npy": np.where(fl == UNLABELLED, 0, fl).astype(np.int64),
             f"{name}_raw_coco17.npy": raw_rs, f"{name}_timestamps.npy": (dst_t * 1000).astype(np.float64)}
    for fn, arr in files.items():                      # temp -> reload check -> rename
        p = os.path.join(a.out_dir, fn); tmp = p + ".part"       # not *.npy: never read as a sequence
        with open(tmp, "wb") as f:
            np.save(f, arr); f.flush(); os.fsync(f.fileno())
        if np.load(tmp).shape != arr.shape:
            raise IOError(f"write check failed for {fn}")
        os.replace(tmp, p)
    mp = os.path.join(a.out_dir, f"{name}_meta.json")
    json.dump(meta, open(mp + ".tmp", "w"), indent=1); os.replace(mp + ".tmp", mp)
    return meta


def done(name, a, cfg):
    mp = os.path.join(a.out_dir, f"{name}_meta.json")
    if not os.path.exists(mp):
        return False
    m = json.load(open(mp))
    return m.get("config_fp") == cfg and all(os.path.exists(os.path.join(a.out_dir, f"{name}{s}.npy"))
                                             for s in ("", "_frame_labels", "_raw_coco17", "_timestamps"))


def refresh_labels_csv(out_dir):
    fls = {}
    for fn in os.listdir(out_dir):
        if fn.endswith("_meta.json"):
            n = fn[:-len("_meta.json")]
            p = os.path.join(out_dir, f"{n}_frame_labels.npy")
            if os.path.exists(p):
                fls[n] = np.load(p)
    write_sequence_labels_csv(os.path.join(out_dir, "sequence_labels.csv"), sequence_labels(fls))
    return len(fls)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--segments", required=True, help="json from omnifall_data.py --segments_out")
    p.add_argument("--video_root", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--rtmo", required=True, help="RTMO-l onnx file")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu", "mps"])
    p.add_argument("--det_thr", type=float, default=0.1)
    p.add_argument("--datasets", nargs="*", default=None, help="only these OmniFall datasets")
    p.add_argument("--shard", default="0/1", help="i/n: process every n-th video starting at i")
    p.add_argument("--time_budget_h", type=float, default=11.0, help="stop cleanly before Kaggle's 12 h limit")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    segs = json.load(open(a.segments))
    names = sorted(n for n, v in segs.items() if a.datasets is None or v["dataset"] in a.datasets)
    i, n = (int(x) for x in a.shard.split("/"))
    names = names[i::n]
    cfg = config_fp(a)
    todo = [nm for nm in names if not done(nm, a, cfg)]
    print(f"{len(names)} videos in this shard, {len(names) - len(todo)} already done, {len(todo)} to do")
    pose, t0, errors, low = Pose(a.rtmo, a.device, a.det_thr), time.time(), [], []
    for k, nm in enumerate(todo, 1):
        if time.time() - t0 > a.time_budget_h * 3600:
            print("time budget reached; run again to continue"); break
        if not os.path.exists(video_path(a.video_root, segs[nm])):
            errors.append((nm, "video file missing")); continue
        try:
            m = process(nm, segs[nm], pose, a, cfg)
            if m["label_coverage"] < MIN_COVERAGE:
                low.append((nm, m["label_coverage"]))
            print(f"[{k}/{len(todo)}] {nm} ({time.time() - t0:.0f} s): {m['frames']} frames @ {TARGET_FPS:g} fps "
                  f"(src {m['src_fps']:.1f}), fall frames {m['fall_frames']}, coverage {m['label_coverage']:.2f}")
        except Exception as e:
            errors.append((nm, f"{type(e).__name__}: {e}"))
            print(f"[{k}/{len(todo)}] {nm}: ERROR {e}", file=sys.stderr)
    total = refresh_labels_csv(a.out_dir)
    print(f"done: {total} videos in {a.out_dir}; errors {len(errors)}; low label coverage {len(low)}")
    rep = dict(errors=errors, low_coverage=low, config_fp=cfg)
    json.dump(rep, open(os.path.join(a.out_dir, f"preprocess_report_shard{i}of{n}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
