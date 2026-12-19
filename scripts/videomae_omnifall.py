"""
videomae_omnifall.py
VideoMAE replication of OmniFall (arXiv:2505.19889), protocol: reports/omnifall/PREREGISTRATION_videomae.md.

Training (GPU T4 x2): fine-tunes MCG-NJU/videomae-base-finetuned-kinetics end to end on the 16 OmniFall classes,
one clip per training segment per epoch, picks the epoch with the best 16-class balanced accuracy on the merged
validation parts. The test parts are not read in this mode.

    python scripts/videomae_omnifall.py train

Test (once, after training): the selected checkpoint on each component's test part, one row per component in the
layout of the paper's Table 3.

    python scripts/videomae_omnifall.py test --checkpoint <dir with best_model.pt>

Inputs: the frames_<config> folders written by kaggle_frames_component.py, attached as notebook inputs.
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np

WORK = "/kaggle/working"
CKPT = "MCG-NJU/videomae-base-finetuned-kinetics"
FPS, T, SIZE = 7.5, 16, 224
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
CLASSES = ["walk", "fall", "fallen", "sit_down", "sitting", "lie_down", "lying", "stand_up", "standing", "other",
           "kneel_down", "kneeling", "squat_down", "squatting", "crawl", "jump"]
FALL, FALLEN = CLASSES.index("fall"), CLASSES.index("fallen")
HP = dict(lr=5e-5, weight_decay=0.05, warmup=0.10, batch=16, epochs=8, seed=42, time_budget_h=10.5)


# ---------------------------------------------------------------------------------------------- data
def find_components(root="/kaggle/input"):
    comps = []
    for sp in sorted(glob.glob(f"{root}/**/frames_*/split_*.json", recursive=True)):
        d = os.path.dirname(sp)
        sg = glob.glob(os.path.join(d, "segments_*.json"))
        if sg and glob.glob(os.path.join(d, "*.npz")):
            comps.append(dict(dir=d, split=json.load(open(sp)), segments=json.load(open(sg[0]))))
    return comps


def segment_list(comps, part):
    out = []
    for c in comps:
        for n in c["split"]["folds"][0].get(part, []):
            f = os.path.join(c["dir"], f"{n}.npz")
            if not os.path.exists(f):
                continue
            v = c["segments"][n]
            for lab, s, e in v["segments"]:
                out.append(dict(file=f, video=n, dataset=v["dataset"], label=int(lab), start=float(s), end=float(e)))
    return out


def clip_indices(n_frames, start, end, rng=None):
    """16 frame indices at 7.5 fps: inside the segment (random position when training) if it is long enough,
    else centred on it and extended into the neighbouring frames; always inside the video."""
    i0, i1 = int(math.ceil(start * FPS - 1e-9)), int(math.floor(end * FPS + 1e-9))
    if i1 - i0 >= T:
        s = rng.randint(i0, i1 - T) if rng is not None else i0 + (i1 - i0 - T) // 2
    else:
        s = int(round((start + end) / 2 * FPS - T / 2))
    s = max(0, min(s, n_frames - T))
    return [min(max(s + k, 0), n_frames - 1) for k in range(T)]


class Clips:
    CACHE = 48                                         # videos kept in memory per loader worker

    def __init__(self, segs, train, seed=0):
        self.segs, self.train, self.seed, self.epoch = segs, train, seed, 0
        self._cache = {}

    def _video(self, f):
        """jpg bytes and offsets of one video; small per-worker cache, since a video has many segments."""
        if f not in self._cache:
            if len(self._cache) >= self.CACHE:
                self._cache.pop(next(iter(self._cache)))
            z = np.load(f); self._cache[f] = (z["jpg"], z["offsets"])
        return self._cache[f]

    def __len__(self):
        return len(self.segs)

    def __getitem__(self, i):
        import cv2
        import torch
        sg = self.segs[i]
        rng = random.Random(hash((self.seed, self.epoch, i))) if self.train else None
        jpg, off = self._video(sg["file"]); n = len(off) - 1
        idx = clip_indices(n, sg["start"], sg["end"], rng)
        frames = [cv2.imdecode(jpg[off[k]:off[k + 1]], cv2.IMREAD_COLOR)[:, :, ::-1] for k in idx]
        h, w = frames[0].shape[:2]
        if self.train:                                # one random resized crop and flip for the whole clip
            area = h * w * rng.uniform(0.6, 1.0); ar = math.exp(rng.uniform(math.log(3 / 4), math.log(4 / 3)))
            cw = int(round(min(w, math.sqrt(area * ar)))); ch = int(round(min(h, math.sqrt(area / ar))))
            x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch); flip = rng.random() < 0.5
        else:
            cw = ch = min(h, w); x0, y0, flip = (w - cw) // 2, (h - ch) // 2, False
        out = np.empty((T, SIZE, SIZE, 3), np.float32)
        for k, f in enumerate(frames):
            c = cv2.resize(np.ascontiguousarray(f[y0:y0 + ch, x0:x0 + cw]), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            out[k] = c[:, ::-1] if flip else c
        out = (out / 255.0 - MEAN) / STD
        return torch.from_numpy(out.transpose(0, 3, 1, 2).copy()), sg["label"]


# ---------------------------------------------------------------------------------------------- metrics
def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    present = sorted(set(y.tolist()))
    rec = [float(np.mean(p[y == c] == c)) for c in present]
    f1s = []
    for c in present:
        tp = int(((p == c) & (y == c)).sum()); fp = int(((p == c) & (y != c)).sum()); fn = int(((p != c) & (y == c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    out = dict(segments=len(y), BAcc=100 * np.mean(rec), Acc=100 * float(np.mean(p == y)), F1=100 * np.mean(f1s))
    for name, cls in (("Fall", {FALL}), ("Fallen", {FALLEN}), ("FallUFallen", {FALL, FALLEN})):
        yt, pt = np.isin(y, list(cls)), np.isin(p, list(cls))
        tp, fp, fn, tn = (pt & yt).sum(), (pt & ~yt).sum(), (~pt & yt).sum(), (~pt & ~yt).sum()
        out[f"{name}_Se"] = 100 * tp / (tp + fn) if tp + fn else float("nan")
        out[f"{name}_Sp"] = 100 * tn / (tn + fp) if tn + fp else float("nan")
        out[f"{name}_F1"] = 100 * 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {k: (round(float(v), 1) if isinstance(v, float) or isinstance(v, np.floating) else v) for k, v in out.items()}


# ---------------------------------------------------------------------------------------------- model
def build_model(device):
    import torch
    from transformers import VideoMAEForVideoClassification
    m = VideoMAEForVideoClassification.from_pretrained(
        CKPT, num_labels=len(CLASSES), ignore_mismatched_sizes=True,
        id2label=dict(enumerate(CLASSES)), label2id={c: i for i, c in enumerate(CLASSES)})
    m = m.to(device)
    if torch.cuda.device_count() > 1:
        m = torch.nn.DataParallel(m)
    return m


def predict(model, ds, device, batch=16, workers=4):
    import torch
    from torch.utils.data import DataLoader
    model.eval(); preds, ys = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x, y in DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers):
            preds.append(model(pixel_values=x.to(device)).logits.float().argmax(1).cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(preds)


def check_classes():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "fall_detection_models", "code", "stgcn_urfd"))
    from omnifall_data import ACTIVITY_LABELS
    assert list(ACTIVITY_LABELS) == CLASSES, "class order differs from the OmniFall taxonomy"


def train(a):
    import torch
    check_classes()
    from torch.utils.data import DataLoader
    torch.manual_seed(HP["seed"]); random.seed(HP["seed"]); np.random.seed(HP["seed"])
    comps = find_components()
    print("components:", [c["dir"] for c in comps], flush=True)
    tr, va = segment_list(comps, "train"), segment_list(comps, "val")
    if a.smoke:
        random.Random(0).shuffle(tr); tr, va = tr[:60 * 16], va[:64]; HP["epochs"] = 1
    print(f"segments: train {len(tr)}, val {len(va)} (test parts not read)", flush=True)
    print("train classes:", {CLASSES[k]: v for k, v in sorted(
        {c: sum(s['label'] == c for s in tr) for c in range(16)}.items())}, flush=True)
    device = "cuda"
    model = build_model(device)
    n_gpu = max(1, torch.cuda.device_count()); micro = 4 * n_gpu; accum = max(1, HP["batch"] // micro)
    tds = Clips(tr, train=True, seed=HP["seed"]); vds = Clips(va, train=False)
    steps_per_epoch = math.ceil(len(tds) / (micro * accum))
    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    plan = dict(total=steps_per_epoch * HP["epochs"]); plan["warm"] = int(HP["warmup"] * plan["total"])

    def lr_at(s):                                      # warm-up then cosine; total follows the epochs that fit
        w, tot = plan["warm"], plan["total"]
        return (s + 1) / max(1, w) if s < w else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - w) / max(1, tot - w))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler("cuda")
    out = f"{WORK}/videomae_smoke" if a.smoke else f"{WORK}/videomae_run"; os.makedirs(out, exist_ok=True)
    json.dump(dict(HP, checkpoint=CKPT, micro_batch=micro, accum=accum, train_segments=len(tr),
                   val_segments=len(va), components=[c["dir"] for c in comps]), open(f"{out}/config.json", "w"), indent=1)
    best, hist, t0, epochs = -1.0, [], time.time(), HP["epochs"]
    for ep in range(HP["epochs"]):
        if ep >= epochs:
            break
        tds.epoch = ep; model.train(); g = torch.Generator().manual_seed(HP["seed"] * 100 + ep)
        dl = DataLoader(tds, batch_size=micro, shuffle=True, generator=g, num_workers=4, drop_last=False,
                        persistent_workers=False)
        loss_sum, n_b, te = 0.0, 0, time.time()
        for i, (x, y) in enumerate(dl):
            with torch.autocast("cuda", dtype=torch.float16):
                loss = torch.nn.functional.cross_entropy(model(pixel_values=x.to(device)).logits.float(),
                                                         y.to(device)) / accum
            scaler.scale(loss).backward(); loss_sum += float(loss) * accum; n_b += 1
            if (i + 1) % accum == 0 or i + 1 == len(dl):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            if ep == 0 and i + 1 == 200:          # pre-registered: fewer epochs if 8 do not fit the session
                per_ep = (time.time() - te) / 200 * len(dl) * 1.15
                fit = int((HP["time_budget_h"] * 3600 - (time.time() - t0)) // per_ep) + 1
                epochs = max(1, min(HP["epochs"], fit)); plan["total"] = steps_per_epoch * epochs
                print(f"about {per_ep / 60:.0f} min per epoch -> {epochs} epochs fit the time budget", flush=True)
            if (i + 1) % 500 == 0:
                print(f"  epoch {ep} step {i + 1}/{len(dl)} loss {loss_sum / n_b:.3f} ({(time.time() - t0) / 60:.0f} min)",
                      flush=True)
        y, pr = predict(model, vds, device)
        m = metrics(y, pr); m.update(epoch=ep, train_loss=round(loss_sum / max(1, n_b), 4),
                                    minutes=round((time.time() - t0) / 60, 1))
        hist.append(m); print("VAL", json.dumps(m), flush=True)
        json.dump(hist, open(f"{out}/val_history.json", "w"), indent=1)
        if m["BAcc"] > best:
            best = m["BAcc"]
            sd = (model.module if hasattr(model, "module") else model).state_dict()
            torch.save(dict(model=sd, epoch=ep, val=m), f"{out}/best_model.pt")
            np.savez(f"{out}/best_val_predictions.npz", y=y, pred=pr)
            print(f"  saved best (val BAcc {best})", flush=True)
    print(f"training done in {(time.time() - t0) / 60:.0f} min; best val BAcc {best}", flush=True)


def test(a):
    import pandas as pd
    import torch
    check_classes()
    comps = find_components()
    ck = torch.load(os.path.join(a.checkpoint, "best_model.pt"), map_location="cpu", weights_only=False)
    from transformers import VideoMAEConfig, VideoMAEForVideoClassification
    cfg = VideoMAEConfig.from_pretrained(CKPT, num_labels=len(CLASSES))
    model = VideoMAEForVideoClassification(cfg); model.load_state_dict(ck["model"]); model = model.to("cuda")
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    print("checkpoint epoch", ck["epoch"], "val", ck["val"], flush=True)
    rows, allseg = [], []
    for c in comps:
        te = segment_list([c], "test")
        if not te:
            continue
        y, pr = predict(model, Clips(te, train=False), "cuda")
        ds = te[0]["dataset"]
        rows.append(dict(test=ds, **metrics(y, pr)))
        allseg += [dict(dataset=ds, video=s["video"], start=s["start"], end=s["end"], label=CLASSES[s["label"]],
                        pred=CLASSES[int(q)]) for s, q in zip(te, pr)]
    R = pd.DataFrame(rows); R.to_csv(f"{WORK}/videomae_test_table3.csv", index=False)
    pd.DataFrame(allseg).to_csv(f"{WORK}/videomae_test_segments.csv", index=False)
    pd.set_option("display.width", 250)
    print("\nTEST (once), Table 3 layout:\n" + R.to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "test"])
    ap.add_argument("--checkpoint", default=f"{WORK}/videomae_run")
    ap.add_argument("--smoke", action="store_true", help="GPU check only: 60 training steps, 64 val segments")
    a = ap.parse_args()
    train(a) if a.mode == "train" else test(a)


if __name__ == "__main__":
    main()
