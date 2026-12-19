# Code

Only the files the two active models need. Earlier versions are in the git history.

## Preprocessing (URFD videos to skeletons)

| File | What it does |
|---|---|
| `preprocess.py` | Checkpointed preprocessing of all 70 URFD videos: RTMO-l pose and Depth-Anything-V2 depth, read straight from the URFD zips. `--resume`, `--status`, `--validate-checkpoints` |
| `preprocess_sequence.py` | Pose and depth for one sequence (used by `preprocess.py`), including the hip fallback when the neck is not visible |
| `make_frame_labels.py` | Per-frame fall labels from the URFD feature CSVs |
| `summarize_preprocessing.py` | Summary table after preprocessing |
| `preprocess_external.py` | The same preprocessing for GMDCSA-24 (external test of the neural stream) |
| `omnifall_data.py` | OmniFall labels: 16 classes to fall/not fall (fall and fallen = 1), segments to per-frame labels at 30 fps, the official OmniFall split in the format `train.py` reads |
| `preprocess_omnifall.py` | OmniFall videos to the same skeleton files as URFD: RTMO-l at the video's own frame rate, then resampled to 30 fps. `--shard i/n` and a time budget for Kaggle sessions; finished videos are skipped |
| `tests_omnifall.py` | 9 offline checks for the two files above (labels, resampling, names, split, one synthetic video end to end) |
| `monocular_neck_height.py` | Neck height above the floor from one RGB camera (Depth-Anything-V2 Metric Indoor, Depth Pro focal length, RANSAC floor plane), the monocular counterpart of `kinect_neck_height.py`. Round 2 options: `--fp16`, `--focal_frames 3`, `--shard i/n` |
| `tests_monocular_height.py` | Geometry checks of the monocular height on synthetic scenes |
| `evaluate_symbolic_omnifall.py` | Symbolic V3 on OmniFall: height sanity per class, URFD-fixed and refitted rules, fusion with the neural ensemble (validation only) |
| `evaluate_test_omnifall.py` | One test evaluation of the models fixed on validation: neural ensemble, URFD fold-0 D symbolic, neural AND refit D fusion; first checks that the weights reproduce the validation probabilities |
| `merge_omnifall_parts.py` | Round 2: links several components' skeletons into one directory and writes the union of their cross-subject splits |
| `evaluate_segments_omnifall.py` | Scores the test predictions per annotated segment, as OmniFall Table 3 does (Fall or Fallen sensitivity, specificity, F1) |

Outputs go to `processed_data/cfg_<fingerprint>/urfd_npy/`. A different configuration gets its own folder, and old outputs are never reused.

## Neural stream: ST-GCN ensemble

| File | What it does |
|---|---|
| `graph.py` | 14-joint skeleton and spatial partitioning |
| `model.py` | Two-stream ST-GCN (paper Eq. 2 to 6) |
| `dataset.py` | 80-frame windows, augmentation, neck-centred coordinates (`--norm_mode window_center`) |
| `train.py` | Training per fold, temperature scaling on validation, checkpoint by validation MCC (`--select val_mcc`), `--no_test` for runs that must not touch test data |
| `scene_groups.py`, `splits.py` | Scene groups and the saved splits (`splits/split_scene_v2.json`). `splits.py` refuses to overwrite a split file |
| `tests_pretraining.py` | 18 checks run before every training (leakage, near-duplicates, `--no_test`, checkpoint selection) |
| `neural_ensemble.py` | Mean of the calibrated probabilities of the 3 seeds. `--mode oof` for URFD (each video scored only by the models of the fold where it is test), `--mode all` for other datasets |
| `external_test.py` | GMDCSA-24 evaluation |

Train the three models and write the ensemble predictions: `bash scripts/train_ensemble.sh`.

## Symbolic stream: improved V3

| File | What it does |
|---|---|
| `kinect_neck_height.py` | Metric neck height on URFD from the Kinect depth: RANSAC floor plane on the background, neck pixel from RTMO, back-projection |
| `symbolic_v3_improved.py` | V3 rules (Eq. 8 to 10) with a 1 s descent window, a minimum drop and V3's latch (variants A, P, B, C, D) |
| `evaluate_symbolic_v3.py` | Inner group CV on train+val per fold, the pre-registered selection rule, one score on test |
| `plot_symbolic_v3.py` | Figures for `reports/symbolic_v3_precision/` |
| `tests_symbolic_v3_improved.py` | 30 checks (rules, causality, split and leakage checks on the real data) |

```bash
python evaluate_symbolic_v3.py              # reports/symbolic_v3_precision/
python plot_symbolic_v3.py
python tests_symbolic_v3_improved.py
```

## Checks

| File | What it does |
|---|---|
| `data_audit.py` | Split integrity: test isolation, duplicate arrays, train/val scene overlap, cross-fold overlap; `reports/data_integrity_audit.json` |
| `tests_data_audit.py` | Tests for `data_audit.py` |

`PROJECT_ROOT` overrides the project root for all scripts.
