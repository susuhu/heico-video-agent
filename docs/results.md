# Research state at the December 13, 2026 handoff

The full test used 4,000 Segment and 2,000 Procedure questions from ten in-distribution sigmoid resection videos. Each video supplied 400 and 200 questions respectively. Official accuracy is the mean of per-video accuracies within each track.

| Backbone | Method | Segment correct / 4,000 | Procedure correct / 2,000 |
| --- | --- | ---: | ---: |
| Qwen3.6-27B | Uniform-64 | 1,941 (48.525%) | 424 (21.20%) |
| Qwen3.6-27B | AKS-64 | 1,926 (48.15%) | 411 (20.55%) |
| Qwen3.6-27B | M5 temporal grammar | 1,563 (39.075%) | 409 (20.45%) |
| Qwen3.5-9B | Uniform-64 | 1,616 (40.40%) | 362 (18.10%) |
| Qwen3.5-9B | M5 temporal grammar | 1,252 (31.30%) | 341 (17.05%) |

The primary 27B comparison used the same Frame-SFT adapter, greedy decoding, thinking disabled, a 448-pixel image-side ceiling and a 512-token final cap. M5 changed frame selection, timestamp presentation, final output constraints and computational cost. Its mean was 18.56 distinct frames, 37.54 image presentations, 5.77 model calls and 72.80 seconds per question. Uniform had 63.98 presentations, one call and 6.59 seconds. AKS had 62.44 presentations, one call and 6.44 seconds. These times exclude shared indexing, model startup and official judging. For 9B, M5 averaged 11.83 distinct frames, 24.20 presentations, 5.80 calls and 27.93 seconds. The different 9B and 27B frame ceilings confound comparisons of model size. Historical 9B AKS used a different adapter and a 256-token cap.

## What the development pilot established

The sealed 96-question cohort used six non-test videos, eight questions per track per video. These videos were seen in frame-level SFT. In the 27B pilot, temporal grammar increased successful clock conversion from 13/21 to 21/21. All 96 official verdicts stayed the same. M5 scored 20/48 Segment and 13/48 Procedure. Uniform scored 25/48 and 11/48. The development evidence supports a formatting improvement. Unknown-event localization remains difficult.

These numbers are archived observations. A one-question run checks execution, and the synthetic walkthrough checks the controller. Neither estimates accuracy. The original study and raw run identifiers are listed in the [provenance record](../provenance/README.md).
