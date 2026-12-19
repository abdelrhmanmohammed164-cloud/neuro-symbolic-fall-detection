"""
monocular_neck_height.py
Neck height above the floor in metres from a single RGB camera (OmniFall videos), the monocular counterpart of
kinect_neck_height.py. Same geometry, with estimated depth and focal length in place of the Kinect's.

Per video:
  1. Metric depth for every decoded frame: Depth-Anything-V2 Metric Indoor (Hugging Face transformers), kept at
     half resolution.
  2. Focal length: Depth Pro's field-of-view head on the middle frame (one frame per video; the camera is
     static). If Depth Pro is not available, a 60 degree horizontal field of view is assumed and reported.
     v2 options (round 2, used for the datasets added then): --focal_frames 3 takes the median over three
     frames (single-frame estimates gave 7 outliers on GMDCSA-24), --fp16 runs the depth model in float16,
     --shard i/n splits the videos over processes (one per GPU).
  3. Floor plane: per-pixel median of up to 25 depth frames (removes the person); the lower 45% of that
     background is back-projected and a plane is fitted with RANSAC (inliers within 3 cm, normal within 35
     degrees of the camera's vertical axis, 50 degrees as a fallback), then refined by least squares.
  4. Neck point: the shoulder midpoint of the RTMO keypoints saved by preprocess_omnifall.py (hip midpoint when
     the shoulders are lost), at the 30 fps output times. Its depth is the 20th percentile of a small patch in
     the time-nearest decoded frame (the person is the nearest surface).
  5. Height = signed distance of the back-projected neck point to the floor plane, metres. Missing -> NaN.

Output: <out_dir>/<seq>_height.npz with height_m (T,), neck_xyz (T, 3), plane (4,), plane_inliers,
floor_rms_m, focal_px, focal_source, img_hw, depth_model. T matches <seq>.npy.

Usage (Kaggle, resumable):
  python monocular_neck_height.py --npy_dir .../omnifall_npy --segments .../segments_<cfg>.json \
      --video_root .../omnifall --out_dir .../heights --device cuda
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

CONF = 0.3
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf"
FOCAL_MODEL = "apple/DepthPro-hf"
DEFAULT_HFOV_DEG = 60.0
FLOOR_FROM = 0.55            # lower 45% of the image
INLIER_M = 0.03
NORMAL_DEG = (35.0, 50.0)
MIN_Z, MAX_Z = 0.3, 15.0


# ------------------------------------------------------------------ geometry (pure, tested)
def focal_from_hfov(width, hfov_deg):
    return 0.5 * width / np.tan(np.radians(hfov_deg) / 2)


def backproject(u, v, z, f, cx, cy):
    """Pinhole back-projection, camera axes: x right, y down, z forward. Square pixels."""
    u, v, z = np.asarray(u, float), np.asarray(v, float), np.asarray(z, float)
    return np.stack([(u - cx) * z / f, (v - cy) * z / f, z], -1)


def fit_floor(bg, f, rng, from_frac=FLOOR_FROM, inlier=INLIER_M, normal_deg=NORMAL_DEG, n_iter=500):
    """Plane n.X + d = 0 through the floor seen in the lower part of a background depth image (metres).
    Returns (plane (4,) with the normal pointing up, i.e. towards -y, n_inliers, rms_m, normal_limit_deg)
    or (None, 0, nan, None) when no plane is found."""
    H, W = bg.shape
    r0 = int(H * from_frac)
    vv, uu = np.mgrid[r0:H, 0:W]
    z = bg[r0:H, :]
    m = np.isfinite(z) & (z > MIN_Z) & (z < MAX_Z)
    if m.sum() < 50:
        return None, 0, float("nan"), None
    pts = backproject(uu[m], vv[m], z[m], f, (W - 1) / 2, (H - 1) / 2)
    if len(pts) > 30000:
        pts = pts[rng.choice(len(pts), 30000, replace=False)]
    for lim in normal_deg:
        best, best_n = None, 0
        for _ in range(n_iter):
            a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
            n = np.cross(b - a, c - a); nn = np.linalg.norm(n)
            if nn < 1e-9:
                continue
            n /= nn
            if abs(n[1]) < np.cos(np.radians(lim)):
                continue
            inl = np.abs(pts @ n - n @ a) < inlier
            if inl.sum() > best_n:
                best, best_n = inl, int(inl.sum())
        if best is not None and best_n >= 0.05 * len(pts):
            P = pts[best]; c = P.mean(0)
            n = np.linalg.svd(P - c, full_matrices=False)[2][-1]
            if n[1] > 0:                                  # image y points down: the floor normal points up
                n = -n
            d = -n @ c
            rms = float(np.sqrt(np.mean((P @ n + d) ** 2)))
            return np.append(n, d), best_n, rms, lim
    return None, 0, float("nan"), None


def neck_pixel(k, conf=CONF):
    """COCO-17 keypoints (17, 3) -> shoulder midpoint, else hip midpoint, else None."""
    def mid(i, j):
        a, b = k[i], k[j]
        ga, gb = np.isfinite(a[2]) and a[2] >= conf, np.isfinite(b[2]) and b[2] >= conf
        if ga and gb:
            return 0.5 * (a[:2] + b[:2])
        if ga:
            return a[:2]
        if gb:
            return b[:2]
        return None
    p = mid(5, 6)
    return p if p is not None else mid(11, 12)


def patch_depth(depth, u, v, radius):
    H, W = depth.shape
    ui, vi = int(round(u)), int(round(v))
    if not (0 <= ui < W and 0 <= vi < H):
        return float("nan")
    p = depth[max(0, vi - radius):vi + radius + 1, max(0, ui - radius):ui + radius + 1]
    p = p[np.isfinite(p) & (p > MIN_Z) & (p < MAX_Z)]
    return float(np.percentile(p, 20)) if len(p) >= 5 else float("nan")


def nearest_index(src_t, dst_t):
    src_t, dst_t = np.asarray(src_t, float), np.asarray(dst_t, float)
    i = np.clip(np.searchsorted(src_t, dst_t), 1, max(1, len(src_t) - 1))
    if len(src_t) == 1:
        return np.zeros(len(dst_t), int)
    left = src_t[i - 1]; right = src_t[np.minimum(i, len(src_t) - 1)]
    return np.where(np.abs(dst_t - left) <= np.abs(right - dst_t), i - 1, i).astype(int)


def heights_from_depth(depths, src_t, kp, dst_t, plane, f, scale, radius):
    """depths: (N, h, w) metres at `scale` x the keypoint resolution; kp: (T, 17, 3) image pixels at dst_t.
    Returns height_m (T,), neck_xyz (T, 3)."""
    T = len(dst_t); h, w = depths.shape[1:]
    fs, cx, cy = f * scale, (w - 1) / 2, (h - 1) / 2
    near = nearest_index(src_t, dst_t)
    H = np.full(T, np.nan); XYZ = np.full((T, 3), np.nan)
    for t in range(T):
        p = neck_pixel(kp[t])
        if p is None:
            continue
        u, v = p[0] * scale, p[1] * scale
        z = patch_depth(depths[near[t]], u, v, radius)
        if not np.isfinite(z):
            continue
        X = backproject(u, v, z, fs, cx, cy)
        XYZ[t] = X; H[t] = X @ plane[:3] + plane[3]
    return H, XYZ


# ------------------------------------------------------------------ models (Kaggle)
class DepthModel:
    def __init__(self, device, model_id=DEPTH_MODEL, fp16=False):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.torch, self.device, self.model_id, self.fp16 = torch, device, model_id, fp16
        self.proc = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()

    def __call__(self, rgb_list, out_hw):
        torch = self.torch
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16 and "cuda" in str(self.device)):
            inp = self.proc(images=rgb_list, return_tensors="pt").to(self.device)
            pred = self.model(**inp).predicted_depth.float()            # (B, h, w) metres
            pred = torch.nn.functional.interpolate(pred[:, None], size=out_hw, mode="bilinear",
                                                   align_corners=False)[:, 0]
        return pred.float().cpu().numpy()


class FocalModel:
    def __init__(self, device, model_id=FOCAL_MODEL):
        import torch
        from transformers import DepthProForDepthEstimation, DepthProImageProcessorFast
        self.torch, self.device = torch, device
        self.proc = DepthProImageProcessorFast.from_pretrained(model_id)
        self.model = DepthProForDepthEstimation.from_pretrained(model_id).to(device).eval()

    def __call__(self, rgb):
        with self.torch.no_grad():
            inp = self.proc(images=rgb, return_tensors="pt").to(self.device)
            out = self.model(**inp)
            post = self.proc.post_process_depth_estimation(out, target_sizes=[rgb.shape[:2]])[0]
        f = post.get("focal_length")
        f = float(f.item() if hasattr(f, "item") else f)
        if not (0.2 * rgb.shape[1] < f < 5 * rgb.shape[1]):
            raise ValueError(f"implausible focal length {f:.0f} px for width {rgb.shape[1]}")
        return f


def focal_indices(n_frames, k):
    """Frames used for the focal length: the middle one (v1, k <= 1), else k frames spread evenly inside
    the video (the ends are skipped: people walk in and out there)."""
    if k <= 1:
        return [n_frames // 2]
    return sorted(set(np.linspace(0, n_frames - 1, k + 2)[1:-1].round().astype(int).tolist()))


def decode(path):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from preprocess_omnifall import read_video, usable_times
    imgs, ts, ts_idx = [], [], []
    for img, t, fps, t_idx in read_video(path):
        imgs.append(np.ascontiguousarray(img[:, :, ::-1])); ts.append(t); ts_idx.append(t_idx)    # BGR -> RGB
    ts = np.asarray(ts)
    return imgs, (ts if usable_times(ts) else np.asarray(ts_idx))


def run_video(name, info, a, depth_model, focal_model, rng):
    out = os.path.join(a.out_dir, f"{name}_height.npz")
    if os.path.exists(out):
        return None
    kp = np.load(os.path.join(a.npy_dir, f"{name}_raw_coco17.npy"))
    dst_t = np.load(os.path.join(a.npy_dir, f"{name}_timestamps.npy")) / 1000.0
    imgs, src_t = decode(os.path.join(a.video_root, info["dataset"], "video", f"{info['path']}.mp4"))
    Hh, Ww = imgs[0].shape[:2]
    scale = 0.5
    oh, ow = int(round(Hh * scale)), int(round(Ww * scale))
    depths = np.empty((len(imgs), oh, ow), np.float32)
    for s in range(0, len(imgs), a.batch):
        depths[s:s + a.batch] = depth_model(imgs[s:s + a.batch], (oh, ow))
    focal_src = "depth_pro"
    # v1: the middle frame; --focal_frames k > 1: median over k frames spread over the video
    fidx = focal_indices(len(imgs), a.focal_frames)
    f_all = []
    if focal_model is not None:
        for j in fidx:
            try:
                f_all.append(focal_model(imgs[j]))
            except Exception as e:                           # noqa: BLE001
                print(f"  focal model failed on {name} frame {j}: {type(e).__name__}: {e}", flush=True)
    f = float(np.median(f_all)) if f_all else None
    if f is None:
        f, focal_src = focal_from_hfov(Ww, DEFAULT_HFOV_DEG), f"assumed_hfov_{DEFAULT_HFOV_DEG:.0f}"
    idx = np.linspace(0, len(depths) - 1, min(25, len(depths))).astype(int)
    bg = np.median(depths[idx], 0)
    plane, n_inl, rms, lim = fit_floor(bg, f * scale, rng)
    if plane is None:
        h = np.full(len(dst_t), np.nan); xyz = np.full((len(dst_t), 3), np.nan)
    else:
        h, xyz = heights_from_depth(depths, src_t, kp, dst_t, plane, f, scale, radius=max(2, round(0.007 * ow)))
    os.makedirs(a.out_dir, exist_ok=True)
    tmp = out + ".part.npz"
    np.savez(tmp, height_m=h, neck_xyz=xyz, plane=plane if plane is not None else np.full(4, np.nan),
             plane_inliers=n_inl, floor_rms_m=rms, normal_limit_deg=np.nan if lim is None else lim,
             focal_px=f, focal_source=focal_src, img_hw=np.array([Hh, Ww]), depth_model=DEPTH_MODEL,
             n_src_frames=len(imgs), n_frames=len(dst_t), focal_all=np.asarray(f_all, float),
             fp16=bool(getattr(depth_model, "fp16", False)))
    os.replace(tmp, out)
    return dict(name=name, frames=len(dst_t), valid=float(np.mean(np.isfinite(h))),
                median_h=float(np.nanmedian(h)) if np.isfinite(h).any() else float("nan"),
                floor_rms_cm=rms * 100, plane_ok=plane is not None, focal_px=round(f, 1), focal=focal_src)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--npy_dir", required=True)
    p.add_argument("--segments", required=True)
    p.add_argument("--video_root", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--no_focal_model", action="store_true")
    p.add_argument("--fp16", action="store_true", help="v2: depth model under float16 autocast (CUDA)")
    p.add_argument("--focal_frames", type=int, default=1, help="v2: median focal over this many frames (v1: 1)")
    p.add_argument("--shard", default="0/1", help="i/n: every n-th video from i (one process per GPU)")
    p.add_argument("--datasets", nargs="*", default=None, help="only these OmniFall datasets")
    a = p.parse_args(argv)
    vids = json.load(open(a.segments))
    names = sorted(n for n in vids if os.path.exists(os.path.join(a.npy_dir, f"{n}_raw_coco17.npy"))
                   and (a.datasets is None or vids[n]["dataset"] in a.datasets))
    si, sn = (int(x) for x in a.shard.split("/"))
    names = names[si::sn]
    print(f"{len(names)} videos with skeletons (shard {si}/{sn}); depth model {DEPTH_MODEL}; fp16 {a.fp16}; "
          f"focal frames {a.focal_frames}", flush=True)
    dm = DepthModel(a.device, fp16=a.fp16)
    fm = None
    if not a.no_focal_model:
        try:
            fm = FocalModel(a.device)
        except Exception as e:                               # noqa: BLE001
            print(f"Depth Pro not available ({type(e).__name__}: {e}); assuming a {DEFAULT_HFOV_DEG:.0f} degree"
                  " horizontal field of view", flush=True)
    rng = np.random.default_rng(0); t0 = time.time(); rows = []
    for i, n in enumerate(names, 1):
        r = run_video(n, vids[n], a, dm, fm, rng)
        if r is None:
            continue
        rows.append(r)
        print(f"[{i}/{len(names)}] {n}: valid {r['valid']:.2f}, median {r['median_h']:.2f} m, floor rms "
              f"{r['floor_rms_cm']:.1f} cm, f {r['focal_px']} px ({r['focal']}) ({time.time() - t0:.0f} s)", flush=True)
    rep = "height_report.json" if sn == 1 else f"height_report_shard{si}of{sn}.json"
    json.dump(rows, open(os.path.join(a.out_dir, rep), "w"), indent=1)
    print(f"done: {len(glob.glob(os.path.join(a.out_dir, '*_height.npz')))} height files", flush=True)


if __name__ == "__main__":
    main()
