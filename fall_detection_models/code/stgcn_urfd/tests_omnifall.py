"""
tests_omnifall.py
Offline checks for the OmniFall adaptation (no network, no real videos, no RTMO weights).

    python tests_omnifall.py
"""
import json
import os
import shutil
import sys
import tempfile
import types

import cv2
import numpy as np

import omnifall_data as OD

RESULTS = []


def test(name):
    def deco(fn):
        def run():
            try:
                fn(); RESULTS.append((name, True, "")); print(f"PASS {name}")
            except Exception as e:
                RESULTS.append((name, False, repr(e))); print(f"FAIL {name}: {e!r}")
        run.__name__ = fn.__name__
        TESTS.append(run)
        return run
    return deco


TESTS = []


@test("fall and fallen are 1; lying down on purpose is 0; bad ids raise")
def _():
    assert OD.is_fall_class(1) and OD.is_fall_class(2)
    assert not any(OD.is_fall_class(i) for i in range(16) if i not in (1, 2))
    assert OD.ACTIVITY_LABELS[6] == "lying" and not OD.is_fall_class(6)
    for bad in (-1, 16):
        try:
            OD.is_fall_class(bad); raise AssertionError("no error")
        except ValueError:
            pass


@test("frame labels: start inclusive, end exclusive, gaps unlabelled, overlaps -> fall")
def _():
    t = np.arange(10) / 10.0                      # 0.0 .. 0.9
    segs = [(0, 0.0, 0.3), (1, 0.3, 0.5), (2, 0.5, 0.7), (6, 0.8, 1.0), (0, 0.45, 0.6)]
    fl = OD.frame_labels(segs, t)
    assert fl.tolist() == [0, 0, 0, 1, 1, 1, 1, -1, 0, 0], fl.tolist()


@test("target times: floor(duration x 30) frames, 1/30 s apart")
def _():
    tt = OD.target_times(2.0)
    assert len(tt) == 60 and np.isclose(tt[1], 1 / 30) and tt[-1] < 2.0
    assert len(OD.target_times(0.0)) == 0


@test("resampling: identity on same times, linear in between, missing stays missing")
def _():
    j = np.zeros((4, 2, 3), np.float32)
    j[:, 0, 0] = [0, 10, 20, 30]; j[:, 0, 1] = 5; j[:, 0, 2] = [0.9, 0.8, 0.7, 0.6]
    j[:, 1] = np.nan; j[1:3, 1] = [1, 1, 0.5]
    src = np.array([0.0, 0.1, 0.2, 0.3])
    same = OD.resample_skeleton(j, src, src)
    assert np.allclose(same[:, 0], j[:, 0])
    mid = OD.resample_skeleton(j, src, np.array([0.05, 0.15, 0.25, 0.35]))
    assert np.isclose(mid[0, 0, 0], 5) and np.isclose(mid[1, 0, 0], 15)
    assert np.isclose(mid[0, 0, 2], 0.8)                     # lower confidence of the two
    assert np.isnan(mid[3, 0, 0])                            # after the last source frame
    assert np.isnan(mid[0, 1, 0]) and np.isnan(mid[2, 1, 0]) and np.isclose(mid[1, 1, 0], 1)


@test("resampling rejects non-increasing source times")
def _():
    try:
        OD.resample_skeleton(np.zeros((2, 1, 3)), [0.1, 0.1], [0.1]); raise AssertionError("no error")
    except ValueError:
        pass


@test("names are unique, file-system safe, and collisions raise")
def _():
    rows = [dict(dataset="le2i", path="Coffee_room/Videos/video (1)", label=0, start=0, end=1, subject=1, cam=0),
            dict(dataset="le2i", path="Coffee_room/Videos/video (1)", label=1, start=1, end=2, subject=1, cam=0),
            dict(dataset="GMDCSA24", path="Subject 1/Fall/01", label=1, start=0, end=2, subject=1, cam=-1)]
    v = OD.group_videos(rows)
    assert len(v) == 2
    for n in v:
        assert "/" not in n and " " not in n and "(" not in n, n
    assert len(v["le2i__Coffee_room__Videos__video_1__cam0"]["segments"]) == 2
    bad = [dict(dataset="d", path="a b", label=0, start=0, end=1), dict(dataset="d", path="a_b", label=0, start=0, end=1)]
    try:
        OD.group_videos(bad); raise AssertionError("no error")
    except ValueError:
        pass


def _rows(paths, subject):
    return [dict(dataset="edf", path=p, label=1, start=0, end=1, subject=subject, cam=0) for p in paths]


@test("official split -> train.py format, disjoint parts, stable fingerprint")
def _():
    parts = {"train": _rows(["a", "b"], 1), "validation": _rows(["c"], 2), "test": _rows(["d"], 3)}
    s1, s2 = OD.build_split(parts, "edf-cs"), OD.build_split(parts, "edf-cs")
    f = s1["folds"][0]
    assert set(f) >= {"train", "val", "test"} and len(s1["folds"]) == 1
    assert len(f["train"]) == 2 and len(f["val"]) == 1 and len(f["test"]) == 1
    assert s1["fingerprint"] == s2["fingerprint"] and s1["mode"] == "omnifall:edf-cs"
    parts["test"] += _rows(["a"], 1)
    try:
        OD.build_split(parts, "edf-cs"); raise AssertionError("no error")
    except ValueError:
        pass


class FakeRTMO:
    """Stands in for rtmlib.RTMO: one person whose neck moves down the image over time."""
    def __init__(self):
        self.t = 0

    def __call__(self, img):
        y = 100 + 3 * self.t; self.t += 1
        k = np.tile(np.array([[320.0, y]]), (17, 1)); k[:, 1] += np.arange(17) * 10
        return k[None], np.full((1, 17), 0.9)


@test("end to end on a synthetic 25 fps video: 30 fps, no frame past the video end, labels, loader")
def _():
    import preprocess_omnifall as P
    from dataset import load_sequences
    tmp = tempfile.mkdtemp()
    try:
        vdir = os.path.join(tmp, "videos", "edf", "video", "s1"); os.makedirs(vdir)
        vw = cv2.VideoWriter(os.path.join(vdir, "fall1.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 48))
        for _i in range(50):                                   # 2.0 s
            vw.write(np.full((48, 64, 3), 128, np.uint8))
        vw.release()
        info = dict(dataset="edf", path="s1/fall1", cam=0, subject=1, segments=[(0, 0.0, 1.0), (1, 1.0, 1.5), (2, 1.5, 2.0)])
        pose = P.Pose.__new__(P.Pose); pose.model, pose.device = FakeRTMO(), "cpu"
        out = os.path.join(tmp, "npy"); os.makedirs(out)
        a = types.SimpleNamespace(video_root=os.path.join(tmp, "videos"), out_dir=out, rtmo="x.onnx", det_thr=0.1)
        name = OD.sequence_name("edf", "s1/fall1", 0)
        m = P.process(name, info, pose, a, P.config_fp(a))
        assert m["src_fps"] == 25.0 and m["frames"] == 59, m      # last source frame at 1.96 s
        x = np.load(os.path.join(out, f"{name}.npy")); fl = np.load(os.path.join(out, f"{name}_frame_labels.npy"))
        assert x.shape == (3, 59, 14, 1) and fl.shape == (59,)
        assert fl[:30].sum() == 0 and fl[30:].all(), fl
        assert m["label_coverage"] == 1.0 and m["fall_frames"] == 29
        assert np.all(x[1, 1:, 1, 0] >= x[1, :-1, 1, 0] - 1e-6)    # neck keeps moving down
        assert P.done(name, a, P.config_fp(a))
        assert not any(f.endswith(".part") for f in os.listdir(out))
        assert P.refresh_labels_csv(out) == 1
        seqs = load_sequences(out)
        assert len(seqs) == 1 and seqs[0]["label"] == 1 and seqs[0]["data"].shape == (3, 59, 14, 1)
    finally:
        shutil.rmtree(tmp)


@test("container timestamps are used only when they start at 0 and increase")
def _():
    import preprocess_omnifall as P
    assert P.usable_times([0.0, 0.032, 0.064, 0.208])          # variable frame rate is fine
    assert not P.usable_times([0.0, 0.032, 0.032])               # repeated time
    assert not P.usable_times([3.0, 3.1])                        # does not start near 0
    assert not P.usable_times([0.0, float("nan")])


@test("URFD folders (no sequence_labels.csv) keep the name rule")
def _():
    from dataset import load_sequences
    tmp = tempfile.mkdtemp()
    try:
        for n in ("fall-01", "adl-01"):
            np.save(os.path.join(tmp, f"{n}.npy"), np.zeros((3, 5, 14, 1), np.float32))
        lab = {s["name"]: s["label"] for s in load_sequences(tmp)}
        assert lab == {"adl-01": 0, "fall-01": 1}, lab
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    for t in TESTS:
        t()
    n_fail = sum(not ok for _, ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - n_fail} passed, {n_fail} failed")
    sys.exit(1 if n_fail else 0)
