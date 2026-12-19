"""
kaggle_download_component.py
CPU-only Kaggle step for a large component (UP-Fall): download and convert its videos with `omnifall prepare`
into /kaggle/working/omnifall/<component>/video, so they are saved as this notebook's output. A later GPU
session (kaggle_prepare_component.py --videos_from <this output>) makes the skeletons and heights without
spending GPU time on the download.

    python scripts/kaggle_download_component.py --component up_fall --config up_fall-cs
"""
import argparse
import json
import os
import subprocess
import sys
import time

WORK = "/kaggle/working"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(REPO, "fall_detection_models", "code", "stgcn_urfd")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--component", required=True)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    t0 = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "omnifall"], check=True)
    sys.path.insert(0, CODE)
    import omnifall
    import omnifall_data as OD
    parts = OD.load_config(a.config)
    rows = [r for v in parts.values() for r in v]
    assert {r["dataset"] for r in rows} == {a.component}
    vids = OD.group_videos(rows)
    split = OD.build_split(parts, a.config, on_overlap="first")
    ov = split.get("overlaps", [])
    subj = {p: {int(r.get("subject", -1)) for r in v} for p, v in parts.items()}
    shared = {f"{x}&{y}": sorted(subj[x] & subj[y]) for x in subj for y in subj if x < y and subj[x] & subj[y]}
    print(len(ov), "videos listed in two parts (kept only in the first of train, val, test); subjects shared "
          "between parts:", shared, flush=True)
    meta = f"{WORK}/labels_{a.config.replace('-', '_')}"; os.makedirs(meta, exist_ok=True)
    json.dump(split, open(f"{meta}/split_{a.config}.json", "w"), indent=1)
    json.dump(vids, open(f"{meta}/segments_{a.config}.json", "w"))
    print(a.config, {k: len(split["folds"][0][k]) for k in ("train", "val", "test")}, "videos", flush=True)
    vdir = f"{WORK}/omnifall/{a.component}/video"; os.makedirs(vdir, exist_ok=True)
    omnifall.prepare(a.component, consent=True, video_dir=vdir, download_dir="/kaggle/temp/downloads",
                     workers=os.cpu_count())
    root = f"{WORK}/omnifall"
    missing = [n for n, v in vids.items() if not os.path.exists(f"{root}/{v['dataset']}/video/{v['path']}.mp4")]
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(vdir) for f in fs) / 1e9
    rep = dict(component=a.component, videos=len(vids), overlapping_videos=len(ov), subjects_shared=shared,
               missing=len(missing), missing_examples=missing[:10],
               size_gb=round(size, 2), minutes=round((time.time() - t0) / 60, 1))
    print(rep, flush=True)
    json.dump(rep, open(f"{meta}/download_report.json", "w"), indent=1)
    assert len(missing) <= 0.02 * len(vids), "too many videos missing"


if __name__ == "__main__":
    main()
