# OmniFall replication with VideoMAE: protocol fixed before any number

Decision of the project owner: work exactly as the OmniFall paper (arXiv:2505.19889) does, with its model. This
replaces the round 2 plan (`PREREGISTRATION_round2.md`: ST-GCN plus symbolic stream), which produced no numbers.

## What the paper fixes, and we copy
- Model: VideoMAE ViT-B pre-trained on Kinetics-400 (about 87M parameters), fine-tuned end to end.
- Task: 16-class classification of each annotated segment (OmniFall taxonomy).
- Data and splits: OF-Staged cross-subject splits per component; training on the union of the train parts.
- Frames: 16 frames at 7.5 fps (a 2.13 s clip).
- Metrics, per test component (their Table 3): 16-class balanced accuracy, accuracy, macro-F1; and sensitivity,
  specificity and F1 for Fall, Fallen and Fall-or-Fallen.

## What the paper does not give (code not released), and our fixed choices
- Checkpoint: `MCG-NJU/videomae-base-finetuned-kinetics` (Hugging Face), new 16-way head.
- Input: frames stored at 7.5 fps with short side 224 px; training crop: random resized crop (area 0.6 to 1.0) to
  224 x 224 and horizontal flip; evaluation: centre crop 224 x 224.
- Training clip per segment: every training segment once per epoch. A segment at least 2.13 s long gives a clip at
  a random position inside it; a shorter one gives the clip centred on the segment, extended into the neighbouring
  frames and kept inside the video.
- Evaluation clip per segment: one clip centred on the segment, built the same way.
- Loss: cross-entropy without class weights. AdamW, learning rate 5e-5, weight decay 0.05, linear warm-up over the
  first 10% of steps then cosine decay, batch 16 (micro-batches of 4 per GPU with gradient accumulation),
  gradient norm clipped at 1, float16 mixed precision, 8 epochs, one seed (42). If 8 epochs do not fit one Kaggle
  session (10.5 h budget), the number of epochs is cut to what fits, decided from the time of the first 200
  training steps, before any validation number exists.
- Model selection: the epoch with the highest 16-class balanced accuracy on the union of the validation parts.

## Deviations we cannot avoid
- CMDFall is not used: its videos need an access request by e-mail. Our training set is OF-Staged without CMDFall.
- UP-Fall's official split lists 198 videos in two parts and shares subjects 11 (train and val) and 15, 16 (train
  and test). A video listed twice stays only in its first part (train, then val, then test); the shared subjects
  are reported.
- GMDCSA-24's test subject was already read once with the ST-GCN models (round 1); its VideoMAE test numbers are
  new, but the subject is not unseen by us.

## Test
Once, after training ends: the selected checkpoint on each component's cross-subject test part, one row per
component in the layout of the paper's Table 3, next to the paper's VideoMAE (OF-Staged CS) row.

## Added before any training number (19 Dec, 19:35 UTC)
- UP-Fall's videos come from 1118 Google Drive archives and the first download stopped after 2 h (Drive refused
  an archive). The download is retried; videos Drive still refuses are left out and listed.
- So that a result exists by the deadline, run A trains now on the components already prepared (CAUCAFall, EDF,
  GMDCSA-24, Le2i, MCFD, OCCU), with exactly the settings above. Run B, the planned model, trains on the same
  components plus UP-Fall when its frames are ready. Only one of them is tested: B if it finishes in time, else A.
  The choice depends only on whether B finishes, never on any score.
- After the overlap rule, UP-Fall keeps train 986, val 0, test 132 videos (every official val video was also in
  train), so UP-Fall plays no part in model selection.

## Added 19 Dec, 21:20 UTC, before any test number
- Run A finished training (27 min, 8 epochs). UP-Fall's third download stopped at once: Google Drive answered
  every archive with a web page instead of the file, and a bug (no force on the retry) ended the run with 1 of
  1118 videos. The bug is fixed and UP-Fall is tried once more, waiting 15 min between attempts.
- Cut-off: if UP-Fall's frames are not ready by 20 Dec, 12:00 UTC, run B is dropped and run A is tested.
