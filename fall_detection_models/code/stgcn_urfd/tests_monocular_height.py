"""
tests_monocular_height.py
Checks of the geometry in monocular_neck_height.py on synthetic scenes with a known answer (no models needed).
Run: python tests_monocular_height.py
"""
import sys
import traceback

import numpy as np

import monocular_neck_height as M

TESTS = []


def test(name):
    def deco(f):
        TESTS.append((name, f)); return f
    return deco


def render_floor(H, W, f, cam_h, pitch_deg):
    """Depth (z, metres) of a flat floor seen by a pinhole camera cam_h above it, pitched down by pitch_deg.
    Pixels that miss the floor (above the horizon) are NaN."""
    cy, cx = (H - 1) / 2, (W - 1) / 2
    vv, uu = np.mgrid[0:H, 0:W].astype(float)
    rays = np.stack([(uu - cx) / f, (vv - cy) / f, np.ones_like(uu)], -1)     # camera frame, z = 1
    p = np.radians(pitch_deg)
    # world up in camera coordinates (camera y points down; pitched down -> up tilts towards -z)
    up = np.array([0.0, -np.cos(p), -np.sin(p)])
    # floor: up . X = -cam_h  ->  s * (up . ray) = -cam_h
    denom = rays @ up
    s = np.where(denom < -1e-6, -cam_h / denom, np.nan)
    return s * rays[..., 2], up


def point_at(u, v, z, f, H, W):
    return M.backproject(u, v, z, f, (W - 1) / 2, (H - 1) / 2)


@test("focal length from a horizontal field of view")
def _():
    assert np.isclose(M.focal_from_hfov(640, 90.0), 320.0)
    assert np.isclose(M.focal_from_hfov(1280, 60.0), 640 / np.tan(np.radians(30)))


@test("floor plane recovered on a synthetic room (camera 1.5 m up, pitched 15 degrees)")
def _():
    H, W, f = 240, 320, M.focal_from_hfov(320, 60)
    bg, up = render_floor(H, W, f, 1.5, 15)
    plane, n, rms, lim = M.fit_floor(bg, f, np.random.default_rng(0))
    assert plane is not None and rms < 0.005, (plane, rms)
    assert np.allclose(plane[:3], up, atol=0.02), (plane[:3], up)
    assert abs(plane[3] - 1.5) < 0.02, plane[3]                  # camera origin is 1.5 m above the floor


@test("floor plane found with a steep camera (pitched 40 degrees, needs the 50 degree fallback)")
def _():
    H, W, f = 240, 320, M.focal_from_hfov(320, 60)
    bg, up = render_floor(H, W, f, 2.5, 40)
    plane, n, rms, lim = M.fit_floor(bg, f, np.random.default_rng(1))
    assert plane is not None and lim == 50.0, lim
    assert abs(plane[3] - 2.5) < 0.03


@test("no plane on a scene without a floor (all depth missing below)")
def _():
    bg = np.full((100, 100), np.nan)
    plane, n, rms, lim = M.fit_floor(bg, 80.0, np.random.default_rng(0))
    assert plane is None and n == 0


@test("noisy floor: plane offset within 3 cm with 2 cm depth noise")
def _():
    H, W, f = 240, 320, M.focal_from_hfov(320, 60)
    bg, up = render_floor(H, W, f, 1.2, 20)
    bg = bg + np.random.default_rng(2).normal(0, 0.02, bg.shape)
    plane, n, rms, lim = M.fit_floor(bg, f, np.random.default_rng(3))
    assert plane is not None and abs(plane[3] - 1.2) < 0.03, plane


@test("neck pixel: shoulders, then one shoulder, then hips, else None")
def _():
    k = np.full((17, 3), np.nan)
    assert M.neck_pixel(k) is None
    k[11] = [10, 20, 0.9]; k[12] = [30, 20, 0.9]
    assert np.allclose(M.neck_pixel(k), [20, 20])
    k[6] = [50, 5, 0.8]
    assert np.allclose(M.neck_pixel(k), [50, 5])
    k[5] = [40, 5, 0.8]
    assert np.allclose(M.neck_pixel(k), [45, 5])
    k[5, 2] = 0.1; k[6, 2] = 0.1
    assert np.allclose(M.neck_pixel(k), [20, 20])


@test("nearest source frame for each output time (variable frame rate)")
def _():
    src = np.array([0.0, 0.04, 0.15, 0.20])
    assert list(M.nearest_index(src, [0.0, 0.019, 0.021, 0.1, 0.17, 0.18, 0.5])) == [0, 0, 1, 2, 2, 3, 3]


@test("height of a neck point: standing 1.4 m and lying 0.2 m, at half resolution")
def _():
    Hf, Wf = 480, 640; f = M.focal_from_hfov(Wf, 60); scale = 0.5
    h, w = int(Hf * scale), int(Wf * scale)
    bg, up = render_floor(h, w, f * scale, 1.6, 15)
    plane, *_ = M.fit_floor(bg, f * scale, np.random.default_rng(0))
    cam = np.array([0.0, 0.0, 0.0])
    want = [1.4, 0.2]
    depths, kps = [], []
    for hh in want:
        # a point 3 m ahead along the floor direction, hh above the floor
        fwd = np.array([0, 0, 1.0]); fwd = fwd - (fwd @ up) * up; fwd /= np.linalg.norm(fwd)
        X = cam + 3.0 * fwd + (hh - 1.6) * up                       # floor is 1.6 m below the camera
        u = X[0] / X[2] * (f * scale) + (w - 1) / 2; v = X[1] / X[2] * (f * scale) + (h - 1) / 2
        d = np.copy(bg); r = 3
        d[int(round(v)) - r:int(round(v)) + r + 1, int(round(u)) - r:int(round(u)) + r + 1] = X[2]
        depths.append(d)
        k = np.full((17, 3), np.nan); k[5] = [u / scale - 1, v / scale, 0.9]; k[6] = [u / scale + 1, v / scale, 0.9]
        kps.append(k)
    H, XYZ = M.heights_from_depth(np.stack(depths), [0.0, 1 / 30], np.stack(kps), [0.0, 1 / 30], plane, f, scale,
                                  radius=2)
    assert np.allclose(H, want, atol=0.05), H


@test("missing neck or missing depth gives NaN, never a low height")
def _():
    d = np.full((1, 50, 50), np.nan)
    k = np.full((2, 17, 3), np.nan); k[1, 5] = [20, 20, 0.9]; k[1, 6] = [22, 20, 0.9]
    H, _ = M.heights_from_depth(d, [0.0], k, [0.0, 0.0], np.array([0, -1.0, 0, 1.0]), 40.0, 1.0, 2)
    assert np.isnan(H).all()



@test("focal frames: v1 takes the middle frame; v2 spreads k frames inside the video, ends skipped")
def _():
    assert M.focal_indices(101, 1) == [50]
    assert M.focal_indices(101, 3) == [25, 50, 75]
    assert M.focal_indices(2, 3) == [0, 1] and M.focal_indices(1, 3) == [0]


def main():
    ok = 0
    for name, f in TESTS:
        try:
            f(); print("PASS", name); ok += 1
        except Exception:
            print("FAIL", name); traceback.print_exc()
    print(f"\n{ok} passed, {len(TESTS) - ok} failed")
    sys.exit(0 if ok == len(TESTS) else 1)


if __name__ == "__main__":
    main()
