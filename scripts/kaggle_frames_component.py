"""
kaggle_frames_component.py
CPU Kaggle step for the VideoMAE replication of OmniFall (arXiv:2505.19889): download one OF-Staged component with
`omnifall prepare`, then store every video as JPEG frames sampled at 7.5 fps (the paper's VideoMAE rate), short
side 224 px. Videos are deleted afterwards, so only the frames are saved as output.

    python scripts/kaggle_frames_component.py --component caucafall --config caucafall-cs

Output (/kaggle/working/frames_<config>/): <video>.npz (jpg bytes + offsets, times in s, original size),
split_<config>.json, segments_<config>.json, frames_report.json. Labels are written as given by OmniFall; nothing
here scores anything.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

WORK = "/kaggle/working"
TMP = "/kaggle/temp"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(REPO, "fall_detection_models", "code", "stgcn_urfd")
FPS = 7.5
SHORT = 224
QUALITY = 90


def sample_times(duration, fps=FPS):
    return np.arange(int(np.floor(duration * fps + 1e-9))) / fps


def video_to_frames(path, out):
    import cv2
    from preprocess_omnifall import read_video, usable_times
    imgs, ts, ti = [], [], []
    for img, t, fps, t_idx in read_video(path):
        h, w = img.shape[:2]; s = SHORT / min(h, w)
        imgs.append(cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img)
        ts.append(t); ti.append(t_idx)
    ts = np.asarray(ts) if usable_times(ts) else np.asarray(ti)
    dur = ts[-1] + (np.median(np.diff(ts)) if len(ts) > 1 else 0.0)
    want = sample_times(dur)
    idx = np.clip(np.searchsorted(ts, want), 0, len(ts) - 1)
    prev = np.clip(idx - 1, 0, len(ts) - 1)
    idx = np.where(np.abs(ts[prev] - want) <= np.abs(ts[idx] - want), prev, idx)   # nearest decoded frame
    bufs = [cv2.imencode(".jpg", imgs[i], [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1].tobytes() for i in idx]
    off = np.cumsum([0] + [len(b) for b in bufs])
    np.savez(out, jpg=np.frombuffer(b"".join(bufs), np.uint8), offsets=off, times=want,
             src_hw=np.array([h, w]), src_frames=len(ts))
    return len(want), dur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--component", required=True)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    t0 = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "omnifall"], check=True)
    sys.path.insert(0, CODE); os.chdir(CODE)
    import omnifall
    import omnifall_data as OD
    parts = OD.load_config(a.config)
    rows = [r for v in parts.values() for r in v]
    assert {r["dataset"] for r in rows} == {a.component}, {r["dataset"] for r in rows}
    vids = OD.group_videos(rows)
    split = OD.build_split(parts, a.config, on_overlap="first")
    ov = split.get("overlaps", [])
    subj = {p: {int(r.get("subject", -1)) for r in v} for p, v in parts.items()}
    shared = {f"{x}&{y}": sorted(subj[x] & subj[y]) for x in subj for y in subj if x < y and subj[x] & subj[y]}
    f = split["folds"][0]
    print(a.config, {k: len(f[k]) for k in ("train", "val", "test")}, "videos;", len(ov),
          "listed in two parts; subjects shared:", shared, flush=True)
    out = f"{WORK}/frames_{a.config.replace('-', '_')}"; os.makedirs(out, exist_ok=True)
    json.dump(split, open(f"{out}/split_{a.config}.json", "w"), indent=1)
    json.dump(vids, open(f"{out}/segments_{a.config}.json", "w"))

    root = f"{TMP}/omnifall"; vdir = f"{root}/{a.component}/video"
    os.makedirs(vdir, exist_ok=True)
    omnifall.prepare(a.component, consent=True, video_dir=vdir, download_dir=f"{TMP}/downloads",
                     workers=os.cpu_count())
    shutil.rmtree(f"{TMP}/downloads", ignore_errors=True)
    print(f"videos ready after {(time.time() - t0) / 60:.0f} min", flush=True)

    from concurrent.futures import ProcessPoolExecutor
    jobs = {n: os.path.join(root, v["dataset"], "video", f"{v['path']}.mp4") for n, v in vids.items()}
    missing = [n for n, p in jobs.items() if not os.path.exists(p)]
    todo = {n: p for n, p in jobs.items() if n not in missing and not os.path.exists(f"{out}/{n}.npz")}
    done, errors, total_s = 0, [], 0.0
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        futs = {n: ex.submit(video_to_frames, p, f"{out}/{n}.npz") for n, p in todo.items()}
        for n, fu in futs.items():
            try:
                k, d = fu.result(); done += 1; total_s += d
                if done % 50 == 0 or done == len(todo):
                    print(f"[{done}/{len(todo)}] frames written ({(time.time() - t0) / 60:.0f} min)", flush=True)
            except Exception as e:                       # noqa: BLE001
                errors.append((n, f"{type(e).__name__}: {e}"))
    shutil.rmtree(root, ignore_errors=True)
    size = sum(os.path.getsize(os.path.join(out, x)) for x in os.listdir(out)) / 1e9
    rep = dict(component=a.component, config=a.config, videos=len(vids), written=done, missing=len(missing),
               missing_examples=missing[:10], errors=errors[:20], n_errors=len(errors), hours=round(total_s / 3600, 2),
               overlapping_videos=len(ov), subjects_shared=shared, size_gb=round(size, 2),
               minutes=round((time.time() - t0) / 60, 1), fps=FPS, short_side=SHORT, jpeg_quality=QUALITY)
    print(rep, flush=True)
    json.dump(rep, open(f"{out}/frames_report.json", "w"), indent=1)
    assert len(missing) + len(errors) <= 0.02 * len(vids), "too many videos missing or broken"


if __name__ == "__main__":
    main()
