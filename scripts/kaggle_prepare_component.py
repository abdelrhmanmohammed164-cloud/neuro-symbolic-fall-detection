"""
kaggle_prepare_component.py
Round 2 data step for one OmniFall component on a Kaggle GPU session (GPU T4 x2, Internet on):
  labels and cross-subject split -> videos (`omnifall prepare`) -> RTMO skeletons at 30 fps (one process per
  GPU) -> neck heights from monocular depth, v2 settings (one process per GPU) -> per-class height check on the
  training part -> zip. Videos stay in /kaggle/temp and are not saved as output.

    python scripts/kaggle_prepare_component.py --component caucafall --config caucafall-cs

Optional, first run only: --check_v1 compares v2 heights with the round 1 (v1) heights on 10 GMDCSA-24
validation videos (needs the step 1 and step 3 notebooks as inputs). Protocol:
reports/omnifall/PREREGISTRATION_round2.md. The test part's videos are processed like the rest (skeletons and
heights are label-free), but no label or score of the test part is read or printed here.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

WORK = "/kaggle/working"
TMP = "/kaggle/temp"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(REPO, "fall_detection_models", "code", "stgcn_urfd")
RTMO_URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/"
            "rtmo-l_16xb16-600e_body7-640x640-b37118ce_20231211.zip")


def sh(cmd, **kw):
    print("$", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)


def setup():
    sh(f"{sys.executable} -m pip install -q omnifall rtmlib")
    # rtmlib installs the CPU onnxruntime, which hides the GPU build: swap them
    sh(f"{sys.executable} -m pip uninstall -y -q onnxruntime onnxruntime-gpu")
    sh(f"{sys.executable} -m pip install -q onnxruntime-gpu")
    libs = sorted(glob.glob("/usr/local/lib/python3*/dist-packages/nvidia/*/lib"))
    os.environ["LD_LIBRARY_PATH"] = ":".join(libs + [os.environ.get("LD_LIBRARY_PATH", "")])
    out = subprocess.run([sys.executable, "-c", "import onnxruntime as o; print(o.get_available_providers())"],
                         capture_output=True, text=True).stdout
    assert "CUDAExecutionProvider" in out, f"onnxruntime-gpu not active: {out}"
    try:
        import transformers  # noqa: F401
        from transformers import DepthProForDepthEstimation  # noqa: F401
    except Exception:
        sh(f'{sys.executable} -m pip install -q -U "transformers>=4.52"')
    import torch
    n = torch.cuda.device_count()
    print("GPUs:", n, [torch.cuda.get_device_name(i) for i in range(n)], flush=True)
    assert n >= 1, "no GPU: Settings > Accelerator = GPU T4 x2"
    return n


def rtmo():
    w = f"{TMP}/weights"; os.makedirs(w, exist_ok=True)
    hits = glob.glob(f"{w}/**/end2end.onnx", recursive=True)
    if not hits:
        sh(f"wget -q -O {w}/rtmo-l.zip {RTMO_URL} && cd {w} && unzip -q -o rtmo-l.zip")
        hits = glob.glob(f"{w}/**/end2end.onnx", recursive=True)
    return hits[0]


def parallel(cmds_by_gpu, log_prefix):
    """Run one command per GPU at the same time; stream each log to a file and stop on any failure."""
    procs = []
    for g, cmd in enumerate(cmds_by_gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1")
        logf = open(f"{WORK}/{log_prefix}_gpu{g}.log", "w")
        print(f"$ [gpu {g}]", " ".join(cmd), flush=True)
        procs.append((subprocess.Popen(cmd, cwd=CODE, env=env, stdout=logf, stderr=subprocess.STDOUT), logf, g))
    last = 0
    while any(p.poll() is None for p, _, _ in procs):
        time.sleep(20)
        if time.time() - last > 300:                     # progress every 5 min
            last = time.time()
            for _, _, g in procs:
                lines = open(f"{WORK}/{log_prefix}_gpu{g}.log").read().strip().splitlines()
                print(f"  gpu {g}: {lines[-1][:200] if lines else '(starting)'}", flush=True)
    for p, logf, g in procs:
        logf.close()
        tail = open(f"{WORK}/{log_prefix}_gpu{g}.log").read().strip().splitlines()[-4:]
        print(f"  gpu {g} exit {p.returncode}:", *tail, sep="\n    ", flush=True)
        assert p.returncode == 0, f"{log_prefix} on gpu {g} failed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--component", required=True, help="omnifall dataset name, e.g. caucafall")
    ap.add_argument("--config", required=True, help="OmniFall config, e.g. caucafall-cs")
    ap.add_argument("--heights", action="store_true", help="also neck heights (symbolic stream; off since the "
                    "user chose the neural stream only, as in the OmniFall paper)")
    ap.add_argument("--check_v1", action="store_true", help="with --heights: v2 against v1 on GMDCSA-24")
    ap.add_argument("--videos_from", default=None,
                    help="glob of an attached input holding omnifall/<component>/video (skips the download)")
    a = ap.parse_args()
    t0 = time.time()
    n_gpu = setup()
    sys.path.insert(0, CODE); os.chdir(CODE)
    sh([sys.executable, "tests_omnifall.py"]); sh([sys.executable, "tests_monocular_height.py"])
    import numpy as np
    import omnifall
    import omnifall_data as OD

    tag = a.config.replace("-", "_")
    OUT = f"{WORK}/npy_{tag}"; HEI = f"{WORK}/heights_{tag}"; ROOT = f"{TMP}/omnifall"
    for d in (OUT, HEI, ROOT):
        os.makedirs(d, exist_ok=True)

    # 1. labels and split (test segments are kept for later steps; nothing here reads their labels)
    parts = OD.load_config(a.config)
    rows = [r for v in parts.values() for r in v]
    names = {r["dataset"] for r in rows}
    assert names == {a.component}, (names, a.component)
    assert list(OD.ACTIVITY_LABELS) == list(omnifall.ACTIVITY_LABELS), "class order changed in the package"
    split = OD.build_split(parts, a.config, on_overlap="first")
    if split.get("overlaps"):
        print(len(split["overlaps"]), "videos listed in two parts of the official split; kept only in the first of "
              "train, val, test", flush=True)
    vids = OD.group_videos(rows)
    f = split["folds"][0]
    print(a.config, {k: len(f[k]) for k in ("train", "val", "test")}, "videos;", len(vids), "in all", flush=True)
    json.dump(split, open(f"{OUT}/split_{a.config}.json", "w"), indent=1)
    json.dump(vids, open(f"{OUT}/segments_{a.config}.json", "w"))
    seg_file = f"{OUT}/segments_{a.config}.json"

    # 2. videos
    vdir = f"{ROOT}/{a.component}/video"
    hits = sorted(glob.glob(a.videos_from)) if a.videos_from else []
    if hits:                                      # videos made by kaggle_download_component.py (CPU session)
        os.makedirs(f"{ROOT}/{a.component}", exist_ok=True)
        if not os.path.exists(vdir):
            os.symlink(hits[0], vdir)
        print("videos from", hits[0], flush=True)
    else:
        os.makedirs(vdir, exist_ok=True)
        omnifall.prepare(a.component, consent=True, video_dir=vdir, download_dir=f"{TMP}/downloads",
                         workers=os.cpu_count())
    missing = [n for n, v in vids.items() if not os.path.exists(f"{ROOT}/{v['dataset']}/video/{v['path']}.mp4")]
    print(len(vids) - len(missing), "of", len(vids), "videos found;", len(missing), "missing", missing[:5], flush=True)
    assert len(missing) <= 0.02 * len(vids), "too many videos missing"
    shutil.rmtree(f"{TMP}/downloads", ignore_errors=True)
    print(f"videos ready after {(time.time() - t0) / 60:.0f} min", flush=True)

    # 3. skeletons, one process per GPU
    model = rtmo()
    parallel([[sys.executable, "-u", "preprocess_omnifall.py", "--segments", seg_file, "--video_root", ROOT,
               "--out_dir", OUT, "--rtmo", model, "--device", "cuda", "--datasets", a.component,
               "--shard", f"{g}/{n_gpu}"] for g in range(n_gpu)], f"skeletons_{tag}")
    from preprocess_omnifall import refresh_labels_csv
    print(refresh_labels_csv(OUT), "videos with skeletons", flush=True)
    shutil.make_archive(f"{WORK}/npy_{tag}", "zip", OUT)
    print(f"skeletons saved after {(time.time() - t0) / 60:.0f} min", flush=True)

    if not a.heights:
        print(f"done (skeletons only) in {(time.time() - t0) / 60:.0f} min:", sorted(os.listdir(WORK)), flush=True)
        return
    # 4. heights v2, one process per GPU
    parallel([[sys.executable, "-u", "monocular_neck_height.py", "--npy_dir", OUT, "--segments", seg_file,
               "--video_root", ROOT, "--out_dir", HEI, "--device", "cuda", "--batch", "16", "--fp16",
               "--focal_frames", "3", "--datasets", a.component, "--shard", f"{g}/{n_gpu}"]
              for g in range(n_gpu)], f"heights_{tag}")
    shutil.make_archive(f"{WORK}/heights_{tag}", "zip", HEI)
    print(f"heights saved after {(time.time() - t0) / 60:.0f} min", flush=True)

    # 5. height check per OmniFall class, training part only (pre-registered gate)
    import pandas as pd
    from evaluate_symbolic_omnifall import frame_classes
    hs, cs = [], []
    for n in f["train"]:
        hp = f"{HEI}/{n}_height.npz"
        if not os.path.exists(hp):
            continue
        h = np.load(hp)["height_m"]; t = np.load(f"{OUT}/{n}_timestamps.npy") / 1000.0
        hs.append(h); cs.append(frame_classes(vids[n]["segments"], t))
    h, c = np.concatenate(hs), np.concatenate(cs)
    rows = []
    for k in sorted(set(c.tolist())):
        m = (c == k) & np.isfinite(h)
        if m.sum() >= 30:
            q = np.percentile(h[m], [10, 50, 90])
            rows.append(dict(cls=OD.ACTIVITY_LABELS[k] if k >= 0 else "(none)", frames=int(m.sum()),
                             p10=round(q[0], 2), median=round(q[1], 2), p90=round(q[2], 2)))
    H = pd.DataFrame(rows).set_index("cls"); print(H.to_string(), flush=True)
    med = H["median"]
    up = np.nanmedian([med.get("standing", np.nan), med.get("walk", np.nan)])
    dn = np.nanmedian([med.get("fallen", np.nan), med.get("lying", np.nan)])
    rep = sorted(glob.glob(f"{HEI}/height_report*.json"))
    R = pd.DataFrame([r for p in rep for r in json.load(open(p))])
    gate = dict(component=a.component, train_videos=len(hs), upright_median=round(float(up), 3),
                down_median=round(float(dn), 3), valid_frames=round(float(R.valid.mean()), 3),
                floor_rms_cm_median=round(float(R.floor_rms_cm.median()), 2), no_floor=int((~R.plane_ok).sum()),
                passes=bool(1.0 <= up <= 1.8 and dn <= 0.6 and up - dn >= 0.6))
    print("height gate (training part):", gate, flush=True)
    json.dump(gate, open(f"{HEI}/height_gate.json", "w"), indent=1)
    H.to_csv(f"{HEI}/heights_by_class_train.csv")
    shutil.make_archive(f"{WORK}/heights_{tag}", "zip", HEI)

    # 6. optional: v2 against v1 on 10 GMDCSA-24 validation videos
    if a.check_v1:
        v1 = sorted(glob.glob("/kaggle/input/**/heights_gmdcsa24/*_height.npz", recursive=True))
        npy1 = sorted(glob.glob("/kaggle/input/**/omnifall_npy/segments_gmdcsa24-cs.json", recursive=True))
        if not (v1 and npy1):
            print("check_v1: round 1 inputs not attached, skipped", flush=True)
        else:
            gd = os.path.dirname(npy1[0]); g_split = json.load(open(f"{gd}/split_gmdcsa24-cs.json"))["folds"][0]
            pick = g_split["val"][::max(1, len(g_split["val"]) // 10)][:10]
            gseg = json.load(open(npy1[0])); sub = {n: gseg[n] for n in pick}
            json.dump(sub, open(f"{TMP}/gm_sub.json", "w"))
            omnifall.prepare("GMDCSA24", consent=True, video_dir=f"{ROOT}/GMDCSA24/video")
            out2 = f"{TMP}/gm_v2"
            sh([sys.executable, "-u", "monocular_neck_height.py", "--npy_dir", gd, "--segments", f"{TMP}/gm_sub.json",
                "--video_root", ROOT, "--out_dir", out2, "--device", "cuda", "--batch", "16", "--fp16",
                "--focal_frames", "3"])
            rows = []
            v1d = os.path.dirname(v1[0])
            for n in pick:
                z1, z2 = np.load(f"{v1d}/{n}_height.npz"), np.load(f"{out2}/{n}_height.npz")
                d = np.abs(z1["height_m"] - z2["height_m"])
                rows.append(dict(video=n, f_v1=float(z1["focal_px"]), f_v2=float(z2["focal_px"]),
                                 focal_agree=abs(float(z2["focal_px"]) / float(z1["focal_px"]) - 1) < 0.05,
                                 median_abs_diff_m=round(float(np.nanmedian(d)), 3)))
            C = pd.DataFrame(rows); print(C.to_string(index=False), flush=True)
            ok = C[C.focal_agree]
            verdict = dict(videos=len(C), focal_agree=int(len(ok)),
                           median_abs_diff_m=round(float(ok.median_abs_diff_m.median()), 3) if len(ok) else None)
            verdict["v2_accepted"] = bool(len(ok) and verdict["median_abs_diff_m"] < 0.05)
            print("v2 vs v1:", verdict, flush=True)
            C.to_csv(f"{WORK}/v2_vs_v1_gmdcsa24.csv", index=False)
            json.dump(verdict, open(f"{WORK}/v2_vs_v1_gmdcsa24.json", "w"), indent=1)
    print(f"done in {(time.time() - t0) / 60:.0f} min:", sorted(os.listdir(WORK)), flush=True)


if __name__ == "__main__":
    main()
