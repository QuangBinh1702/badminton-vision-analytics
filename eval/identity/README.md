# Identity evaluation set (who is P1..P4)

Hand labels for scoring the four-player tracker: at each labelled time, a point on the chest of every player
who is visible (`null` = hidden, not scored). Slot order: P1/P2 = near side left→right at the start, P3/P4 = far
side left→right. Identity is the *person* (clothes), not the slot's current position, so a tracker that swaps
two partners after they cross is scored wrong.

| file | clip | span | labelled points |
|---|---|---|---|
| `vid194049_0-20s.json` | `D:\VID20261203194049.mp4` | 0-19 s, every 1 s (+ P4 every 0.4 s from 13-17.4 s) | 86 |
| `vid195615_90-120s.json` | `D:\VID20261205195615.mp4` | 90-118.5 s, every 1.5 s | 80 |
| `vid201259_150-180s.json` | `D:\VID20261203201259.mp4` | 150-178.5 s, every 1.5 s | 73 |

Provenance / limits: made by reading frames with the tracker's boxes drawn over them. Where the tracker's box
was on the right person the label is the middle of that box (clip 1 P1-P3 mostly: this favours the tracker that
drew the boxes, SlotTracker); where it was wrong or absent the point was read off the gridded frame. 239 points over
3 clips is small: differences of less than ~8 points between two trackers are noise (a single swap that lasts 10 s
moves a clip by 10-15 points). Check the labels in `tools/label_players.py serve` before trusting them, and add
more clips before drawing conclusions.

## Tools

```
# label / review (browser page, standard library only; the tracker's guess is pre-drawn, Enter accepts it)
python tools/label_players.py serve D:/clip.mp4 eval/identity/clip.json --court court.json --records run.pkl --start 12 --end 42
# contact sheets of boxes + labels without a browser
python tools/label_players.py sheet D:/clip.mp4 eval/identity/clip.json --records run.pkl --out sheets/clip --crop 450,380,1350,760
# run a tracker on a clip and score it (detector outputs cached on disk)
python tools/track_clip.py D:/clip.mp4 --court court.json --start 90 --dur 30 --tracker slot --perspective \
    --labels eval/identity/vid195615_90-120s.json --det-cache runs/det.pkl --out runs/slot_persp.pkl
# score existing runs (pipeline caches <out>_cache.pkl or track_clip pickles)
python tools/eval_identity.py eval/identity/vid195615_90-120s.json runs/slot_persp.pkl --offset 5400 -v
```

A label counts as *correct* when the slot's box on the detection frame nearest in time (within 0.1 s) holds
the labelled point, *swap* when that box holds another labelled player, *wrong* for any other box, *missing* when
the slot has no box.

## Results (fresh end-to-end runs with `tools/track_clip.py`, real frames, 239 points)

| tracker | correct | wrong | missing | per clip (correct %) |
|---|---|---|---|---|
| SlotTracker, committed default | 80.3 | 13.8 | 5.9 | 90 / 80 / 70 |
| SlotTracker, `perspective_height=True` | **87.4** | **7.1** | 5.4 | 85 / 80 / 99 |
| MotTracker (ByteTrack-style prototype) | 61.5 | 25.1 | 13.4 | 67 / 40 / 78 |

MotTracker was a ByteTrack-style prototype (all persons tracked, two-stage association). It was never wired into the
pipeline and its code has been removed (Dec 2026) after this result. Replaying logged detections it reached 65-84 %
depending on small parameter changes (gates, which boxes may teach a look), and the real-frame run above landed at the
bottom of that range: identity flips cascade and the result is not stable. If revisited, solve identity offline on
tracklets (whole-video assignment) instead of online binding.

## Clips waiting for labels (tracker guess pre-computed)

Two more videos (`D:/cặp Hữu Chính vs double Huy.mp4`, `D:/Huy nhỏ + Trung vs cặp Tuấn Anh.mp4`) have been run for
30 s segments with the committed default tracker; the pickles are in `eval/identity/prelabels/` and the auto-detected
courts in `eval/courts/`. They are NOT labelled: identities of the black-shirt players / side-on camera are too
ambiguous to label reliably from stills, so please label them yourself (Enter accepts the pre-drawn guess):

| name | video | court | start (s) | offset (frames) |
|---|---|---|---|---|
| e0a | cặp Hữu Chính vs double Huy | huu_chinh_vs_double_huy.json | 60 | 3600 |
| e0b | same | same | 200 | 12000 |
| e1a | Huy nhỏ + Trung vs cặp Tuấn Anh | huy_nho_trung_vs_tuan_anh.json | 60 | 3600 |
| e1b | same | same | 200 | 12000 |

```
python tools/label_players.py serve "D:/Huy nhỏ + Trung vs cặp Tuấn Anh.mp4" eval/identity/e1a.json \
    --court eval/courts/huy_nho_trung_vs_tuan_anh.json --records eval/identity/prelabels/e1a_default.pkl \
    --offset 3600 --start 60 --end 90
```

Caveat: per `training/README.md` the detector was trained/validated/tested on these videos (and on VID…201259 /
VID…195615), so detection-level results on them are optimistic. Only `vid194049` is unseen by the detector.

## Self-supervised ReID fine-tune (training/reid_finetune.py, tools/harvest_reid.py)

The generic ReID network (`yolo26n-reid.onnx`) is fine-tuned on tracklet crops from four of our videos (420 tracklets,
5510 crops, no identity labels; the three labelled clips' time ranges ±3 s were left out, and `VID20261203194049` was not
harvested at all).  Contrastive loss between coexisting tracklets + a pull towards the original embedding (`--kd 0.5`).
It trains on a CPU in 4-20 minutes (0.7-1 s/step); AUC on the labelled crops plateaus after ~400 steps.

ReID only (`tools/eval_reid.py`, 3 clips, mean; crops of the whole box, as measured on 19 Dec; 'emb' = network alone, 'full' = descriptor used by the tracker):

| network | emb AUC | full AUC | AUC P4 pairs (full) | AUC P3-vs-P4 (full) |
|---|---|---|---|---|
| original | 0.869 | 0.926 | 0.933 | 0.851 |
| fine-tuned 1200 steps | 0.934 | 0.953 | 0.945 | 0.883 |

Again on 29 Dec with crops cut as the tracker does (middle half of the box, `Appearance.CROP_W`), which is what counts:

| network | emb AUC | full AUC | AUC P4 pairs (full) | AUC P3-vs-P4 (full) |
|---|---|---|---|---|
| original | 0.919 | 0.957 | 0.961 | 0.917 |
| `reid_ft.onnx` | 0.966 | 0.976 | 0.972 | 0.941 |

End to end (SlotTracker, `--reid <network>`; the 300/1200-step networks were local CPU pilots and are no longer kept, same 239 labelled points, correct %):

| ReID | default | `--perspective-height` | per clip (default) |
|---|---|---|---|
| original | 80.3 | 87.4 | 90 / 80 / 70 |
| fine-tuned, 300 steps | 89.5 | 88.7 | 86 / 90 / 93 |
| fine-tuned, 1200 steps | 89.1 | 90.0 | 86 / 90 / 92 |

Caveats: <~8 points is noise here; clips 2 and 3 come from videos that were harvested at other times (same hall,
same players), so part of the gain is adapting to that venue; the only video the ReID never saw (clip 1) is unchanged
within noise (90 -> 86 / 91).  A fair generalisation test needs a labelled clip from a new hall.

`weights/reid_ft.onnx` (the Colab run, 1500 steps) matches the local 1200-step network on the labelled crops (full AUC 0.953
vs 0.953). End to end it scores 90.0 % with `--perspective-height` (identical to the local one) but 78.7 % by default: clip 3
hinges on ONE swap of the two far players at ~153 s that is either corrected at ~156 s (local network) or never (original and
Colab network). Treat the default-mode end-to-end difference between the fine-tuned networks as that single event, not as
a quality gap.

### Far-partner swap at ~153 s (clip 3): cause and fix

Cause: P3/P4 (teal-shirt man, pink-top woman) cross and then stand close together for ~8 s. `SlotTracker._check_swap`
(names swapped back when both partners look more like the other's player) never ran: it skipped while the two boxes
overlapped (they overlapped the whole time) and while the learnt looks were not yet `_distinct` (few clear views of
the far player).  Meanwhile the evidence was overwhelming (each box 0.80-0.88 similar to the OTHER slot's look vs
0.55-0.70 to its own).  Fix: overlap / not-yet-distinct no longer block the check, they raise the bar
(`STRONG_GAIN = 0.25`, each box >= 0.05 more like the other's look, `_has_reid` only).

Result with `weights/reid_ft.onnx` (correct %, 239 points): default 78.7 -> 91.2, `--perspective-height` 90.0 -> 92.5
(wrong 5.0 -> 1.7).  Only one labelled event drives most of it: confirm on more clips before trusting the size of the gain.

## Robust evaluation and later improvements (Dec 2026)

Single runs are misleading: the detector runs every 6th frame at 60 fps, and shifting the first detection by a few
frames moves a clip by several points (one run per configuration over-states differences and gains; the 91-92 % above
are single runs).  `tools/sweep_identity.py` scores each clip from 6 start offsets, with a 30 s warm-up before the first
label (not possible for clip A, which starts at 0 s), and reports per-clip mean / worst:

```
python tools/sweep_identity.py \
    --clip eval/identity/vid194049_0-20s.json eval/courts/vid194049.json D:/VID20261203194049.mp4 \
    --clip eval/identity/vid195615_90-120s.json eval/courts/vid195615.json D:/VID20261205195615.mp4 \
    --clip eval/identity/vid201259_150-180s.json eval/courts/vid201259.json D:/VID20261203201259.mp4 \
    --reid weights/reid_ft.onnx --detector weights/yolox_s_badminton_v1.onnx --pose weights/rtmpose_s.onnx \
    --offsets 0 1 2 3 4 5 --warm 30 --workers 3 --cache "runs/det_{name}.pkl" [--set NAME=VALUE ...]
```

`--set` takes numbers only: `NAME=V` sets a `SlotTracker` constant, `Appearance.NAME=V` an `Appearance` one,
`Detector.NAME=V` a `YoloxDetector` one.  Detector outputs are cached per clip (first run is slow, ~25 min; later ~10).

Mean correct %, 3 clips x 6 offsets (`reid_ft.onnx`), **raw tracker output** (gaps not filled; for what a viewer sees use the
"shown" figures in the next section). Each change was kept only if it helped:

| change | A | B | C | all | mean of worst offset |
|---|---|---|---|---|---|
| state of 19 Dec | 85.7 | 92.7 | 97.3 | 91.9 | 89.1 |
| `Appearance.CROP_W = 0.5` (looks from the middle half of the box width) | 85.3 | 94.4 | 98.6 | 92.8 | 90.8 |
| `SlotTracker.REJOIN_OUT = 1` (a slot lost > 2 detections may retake a box outside the lines if it looks like its player) | 85.3 | 96.2 | 98.6 | 93.4 | 91.2 |
| `HOLD_S = 1.5` (output keeps the last box of a hidden player up to 1.5 s, flag `tracker.held`) | 90.1 | 97.7 | 99.8 | 95.9 | 93.6 |
| `FAR_ALWAYS = 1` (far-half crop detected on every detection) | 92.8 | 97.9 | 99.3 | **96.7** | **95.2** |

Notes:
- CROP_W: 100 % 91.9, 70 % 92.1, **50 % 92.8**, 35 % 91.8, 25 % 90.4. With the original ReID network 100 % -> 50 % gave
  89.7 -> 91.2 (B 87.5 -> 94.0), so it is not specific to the fine-tuned net.
- No effect, dropped: `W_APP` 2-6 (8 worse), `STEP_OUT_CONT` 0.6, `CROP_H` 0.7 / 0.85, extending `_prefer_own_weak` to
  strong boxes, `Detector.far_on_miss_only = 0` alone (the far crop only runs below two far players, so it changes nothing).
- HOLD_S 3.0 gave identical numbers to 1.5.  The held box is not a detection (never learnt from, `miss` keeps counting);
  it is scored as "correct" when the player has not moved, so the figure is a little flattering.  Tests run with it off
  (`tests/conftest.py`).
- FAR_ALWAYS costs one more detector pass per detection (~0.12 s on CPU, ~ the full-frame pass); without it 95.9.
- Continuous run before scoring (live-like, tracker started 90 s / 150 s before the labelled window, state of 93.4):
  B 95.8, C 98.6 (warm 30: 96.2 / 98.6) - no look drift over 2.5 min.
- Detector oracle (any box with conf >= 0.10 holds the label point): B and C 100 % strong boxes for all four players;
  clip A P4 20/26 strong, 4 weak, 2 none.  What is left in A is crowd / merged boxes on the far side and P3 hidden behind
  the near pair (9 s, 18 s).
- All of this was tuned on these three clips: expect less on a new hall.

## Outsiders and crossings (24 Dec 2026)

`sweep_identity.py` now reports two scores: the raw tracker output, and **shown** = after `finalize_tracks` (gaps filled,
smoothed), which is what the video, the statistics and live mode (1.3 s latency) use. `--dump DIR` keeps the records.

| state (`reid_ft.onnx`) | raw | shown A / B / C | shown | wrong | missing | mean of worst offset |
|---|---|---|---|---|---|---|
| 19 Dec | 91.9 | 92.1 / 92.9 / 98.6 | 94.5 | 3.7 | 1.8 | 91.1 |
| table above, last row | 96.7 | 92.8 / 98.8 / 99.3 | 97.0 | 2.2 | 0.8 | 95.6 |
| + `TORSO` | 96.9 | 93.2 / 98.3 / 99.3 | 97.0 | 1.9 | 1.1 | 93.7 |
| + `OUT_MEM`, `OUT_BACK` | 98.2 | 97.5 / 99.6 / 98.9 | 98.6 | 1.3 | 0.1 | 97.6 |
| + `HOLD_BARE_S` = 0.4 and `_is_partner` | 98.1 | 97.5 / 99.6 / 98.9 | 98.6 | 1.3 | 0.1 | 97.6 |
| + fixes from code review, 29 Dec (**current**) | 97.7 | 96.7 / 99.6 / 99.1 | **98.5** | 1.5 | 0.0 | **97.2** |

- Cause of most outsider errors: accepted boxes ended 6-8 m behind the baseline. The "legs hidden, estimate the feet" rules
  (`_recover_feet`, `_estimate_occluded_feet`, `_snap_far`) took a complete, smaller person further back for our player cut
  off at the knees: with a low camera both heads are at the same height. `TORSO` compares the shoulder-hip length with the
  size expected at both places (`_stands_far`); needs pose (`rtmpose_s.onnx`).
- `OUT_MEM`: looks of people outside the lines, sampled once a second while all our players are visible. Share of outsiders
  passing a look threshold that keeps 95 % of the player's own boxes: B P3 24 -> 5 %, C P4 12 -> 5 %, A P3 8 -> 3 %.
- With the original ReID network (`yolo26n-reid.onnx`, the default) the current tracker scores 97.7 shown (95.0 / 99.2 / 99.1,
  mean of worst 95.5); with `TORSO=0 OUT_MEM=0 HOLD_BARE_S=99` it scores 95.4 (91.5 / 96.7 / 97.9, mean of worst 92.7).
- Code review fixes: no change overall within noise. The one that matters on footage is `_merge_far` no longer dropping a far
  player nested in a near player's box: clip A 97.3 -> 96.7 (about 3 of 516 judged points), but on the unlabelled windows P4 of D is kept for ~4 s
  (25.7-29.7 s) where he was lost and no longer jumps to an outsider at 33 s, and P4 of C2 no longer jumps to his partner at 13-14 s.
- `ENTER_FAR`: a far player a few pixels behind the baseline may start in an empty slot, but only after `ENTER_WAIT_S` = 1 s.
  Without the wait a spectator became P4 at once (clip A, start at 7 s) because the real player's box was missing for one frame.
- `HOLD_S` adds only ~0.4 to the shown score (2.5 to the raw one): most hidden moments are short and interpolated anyway.
- Second set, no labels, judged by eye on film strips: 5 videos x 2 min, used for finding these causes (121 of ~9500
  quarter-second samples wrong before, 48 of those still wrong after), then 5 x 1 min never looked at before (A 322 s, B 260 s,
  C 598 s, D 310 s, E 287 s): better or equal overall in each of the five (a few samples worse in C), including a 5 s P1/P2 swap in D that is gone.
- Clip A: somebody handles the camera at 250-278 s. A fixed court file is wrong after that (line match 0.28); the product
  follows the move, a test harness with a fixed court does not.
- The two court files of the team clips (D, E) were swapped until 24 Dec; the prelabels and the ReID harvest of those two made
  before then used the wrong court. The prelabels were regenerated.
- Distance (`_calm_path`): near players' tracks moved to the far half with realistic pixel jitter came out +46 % too long;
  now about +1 % (near players -6 %). Simulation only, no measured ground truth.
