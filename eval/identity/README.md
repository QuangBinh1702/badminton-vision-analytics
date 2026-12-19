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

ReID only (`tools/eval_reid.py`, 3 clips, mean; 'emb' = network alone, 'full' = descriptor used by the tracker):

| network | emb AUC | full AUC | AUC P4 pairs (full) | AUC P3-vs-P4 (full) |
|---|---|---|---|---|
| original | 0.869 | 0.926 | 0.933 | 0.851 |
| fine-tuned 1200 steps | 0.934 | 0.953 | 0.945 | 0.883 |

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
