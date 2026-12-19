# OmniFall, symbolic stream with monocular depth: protocol fixed before any number

Data: OmniFall `gmdcsa24-cs` (GMDCSA-24, cross-subject). Train: subjects 1 and 3. Validation: subject 2.
Test: subject 4, not read by any code in this step.

## Neck height (monocular_neck_height.py)
- Metric depth: Depth-Anything-V2 Metric Indoor Base. Focal length: Depth Pro field of view (one frame per video);
  if Depth Pro fails, a 60 degree horizontal field of view, reported per video.
- Floor plane, neck point and height as in kinect_neck_height.py (RANSAC on the lower 45% of the per-pixel median
  depth; shoulder midpoint, hip midpoint as fallback; 20th percentile of a small depth patch).
- Missing heights are never treated as low (2.0 m), as in V3.

## Sanity gate (before any rule is scored)
On training videos, using the OmniFall classes: the median neck height of upright frames (standing, walk) must be
1.0 to 1.8 m, the median of fallen/lying frames at most 0.6 m, and the gap at least 0.6 m. If the gate fails the
symbolic numbers are reported as "height not valid" and no fusion is chosen from them.

## Symbolic models
- Primary: URFD thresholds, not refitted (report symbolic_v3_precision, section 8): fold-0 D
  (tau_h 0.60, tau_v 0.893, delta 0.30, tau_s 0.445). GMDCSA-24 has long lying periods, which is the case
  section 8 names for D.
- Secondary (descriptive): URFD fold-1 C fixed; and A, B, C(0.30), D(0.30) refitted on the training subjects only
  (V3's grid, best training MCC; tau_s from training 'fallen' frames).

## Fusion with the neural stream (mean of the 3 ST-GCN seeds, threshold 0.5)
Candidates: neural OR symbolic, neural AND symbolic (each symbolic model), and neural gated by a low neck
(neural alarm only if the neck was below 0.60 m at some point in the last 3 s).
Selection on validation: highest video-level MCC; ties within 0.01 -> higher frame-level MCC -> fewer parts.
The chosen fusion and the primary symbolic model are evaluated once on the test subject in a later step.

## Reported
Frame and video level TP/FP/FN/TN, precision, recall, specificity, F1, MCC; heights per class; floor RMS;
GMDCSA24 Subject_2 Fall_03 (OmniFall labels it lying, the source dataset a fall onto a bed) reported with and
without, labels unchanged.
