> Superseded before any round 2 number by `PREREGISTRATION_videomae.md` (the project owner chose an exact
> replication of the OmniFall paper with VideoMAE).

# OmniFall round 2: more staged data, then improve both streams. Protocol fixed before any round 2 number

Written after the round 1 test (GMDCSA-24 subject 4) was read once. Everything below is decided on training and
validation data only. The round 1 test numbers are not used to choose anything.

## Data
- OF-Staged components that `omnifall prepare` downloads without an access request: CAUCAFall, Le2i, MCFD, EDF,
  OCCU, UP-Fall, plus GMDCSA-24 from round 1. CMDFall needs an e-mail request and is left out until access is
  granted. Order of preparation: CAUCAFall, Le2i, MCFD, EDF, OCCU, UP-Fall (UP-Fall last: largest, slowest).
- Official OmniFall cross-subject splits per component (`<component>-cs`). Training = union of the `train` parts,
  validation = union of the `val` parts. MCFD has only a train part and is used for training only.
- Test parts are not loaded until the last step. GMDCSA-24's test subject was read in round 1, so any GMDCSA-24
  test number in round 2 is reported as a second look; the new components' test parts are read for the first time.
- Same preprocessing as round 1 (RTMO-l, 14 joints, 30 fps, fall and fallen = 1).
- Added before any round 2 score, when the UP-Fall labels were first loaded: the official `up_fall-cs` split
  lists some videos in two parts. Such a video stays only in the first part in the order train, val, test, so
  nothing is evaluated on a video that is also trained on. The videos moved are listed in the split file.

## Neck height (symbolic input)
- New components: `monocular_neck_height.py` v2: same depth model, floor and neck geometry as v1, with the depth
  model in float16 (`--fp16`), the focal length as the median of Depth Pro over three frames (`--focal_frames 3`;
  v1 used one frame and gave 7 focal outliers on GMDCSA-24), and one process per GPU (`--shard`).
- GMDCSA-24 keeps its v1 heights. v2 is also run on 10 GMDCSA-24 validation videos and compared with v1
  (median absolute height difference reported; v2 is used only if it is below 5 cm on videos whose focal lengths
  agree within 5%).
- Sanity gate per component, on its training videos, as in round 1 (upright 1.0 to 1.8 m, fallen/lying at most
  0.6 m, gap at least 0.6 m). A component that fails is left out of every symbolic choice and reported as such.

## Neural candidates (3 seeds each, mean of the 3 probabilities, threshold 0.5)
- N1: round 1 settings (Adadelta, window_center, best epoch by validation MCC), trained on the union.
- N2: N1 with AdamW, lr 1e-3, weight decay 1e-2 (stronger regularisation; round 1 overfitted: train loss about
  0.01, validation loss about 1.3).

## Symbolic candidates
- S0: URFD fold-0 D thresholds, not refitted (round 1 primary).
- S1: D (delta 0.30) refitted on the union of the training parts (round 1 refit used two people only).

## Fusion candidates
neural OR symbolic, neural AND symbolic, neural gated by a low neck (below 0.60 m in the last 3 s), with the chosen
neural model and each symbolic model.

## Selection (validation union only)
Primary score: segment-level "fall or fallen" F1 as in OmniFall Table 3 (one decision per annotated segment: at
least half of its frames are alarms). Ties within 1 point: frame-level MCC, then the simpler model (N1 over N2,
S0 over S1, fewer parts). Neural, symbolic and fusion are chosen in that order.

## Test (once, at the end)
The chosen neural, symbolic and fusion models on each component's cross-subject test part: segment level
(OmniFall Table 3 columns) and frame and video level. Reported per component and pooled, next to OmniFall's rows
for the same component.
