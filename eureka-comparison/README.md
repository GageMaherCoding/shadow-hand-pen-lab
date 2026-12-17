# Eureka on the MuJoCo Shadow Hand

This experiment compares Farama's standard dense rotation reward with reward recipes proposed through a small, local adaptation of Eureka. The hand starts with a pen in its grasp and aims for an 8° or 12° turn. A success requires the pen to be within 5° and in contact with the hand on each of the final ten simulator steps, with zero drops during the episode.

## What came from Eureka

The port in [`eureka_search.py`](../eureka_search.py) adapts two parts of the original MIT-licensed implementation. It samples logged reward components and summarizes each component with its maximum, mean, and minimum. It selects the best candidate in a round and keeps the incumbent unless the new candidate beats it. The [original license](../LICENSE-Eureka.txt) accompanies the port. [Source at the pinned revision](https://github.com/eureka-research/Eureka/blob/9eee42808b52d8abc14845d1547bfde886403ccc/eureka/eureka.py#L237-L300)

Eureka's Isaac Gym training jobs and TensorBoard input are replaced by local CPU PPO and CSV files. Its success-based candidate ranking prioritizes held targets, then fewer drops, then lower mean final pen-axis error. It checks that every candidate was evaluated on the full selection split. ChatGPT proposes recipe files before training and reads the reflection between rounds. The local program trains, records the reward components, and ranks the candidates.

## What the rewards do

The new [`ShapedReward`](../pen_rewards.py) wrapper reads a JSON object with named weights. It calls the same simulator step and returns the same observations and episode boundaries. It returns a weighted sum in place of Farama's reward and records the contribution of each term. A recipe with only `native_rotation` at weight 1 gives the original reward exactly.

| Term | What the policy is rewarded for |
| --- | --- |
| `native_rotation` | The original Farama dense reward. |
| `axis_error` | Smaller geometric angle error, measured in radians. |
| `axis_progress` | Reducing geometric angle error from the preceding step. |
| `held_alignment` | Aligning the pen with the target while touching it. The bonus falls smoothly as angle error grows. |
| `grip` | Avoiding steps with no contact between the hand and pen. |
| `drop` | Avoiding a drop, defined by the pen center going below 4 cm. The penalty continues until reset. |

## How the comparison was controlled

The standard policy and each recipe use seed 19, 204,800 training steps, the same PPO hyperparameters, and the same goal-relative observations. Wrist commands remain fixed. Each run uses the eight development trials to select a checkpoint. The 16 selection trials are used for reward feedback and comparison between candidates. The final 24 trials are reserved until the adapted recipe is frozen.

## Reward search on the Mac

In the first round, [`axis-and-hold.json`](recipes/axis-and-hold.json) used geometric angle error, contact-gated alignment, and a drop penalty. [`native-and-progress.json`](recipes/native-and-progress.json) kept part of the standard reward and added progress, grip, alignment, and drop terms. The first recipe won with 5 holds in 16 trials. Its [reflection](round-1.md) showed four holds on 8° turns and one on 12° turns.

For round two, ChatGPT proposed adding one term to the winner. The new `axis_progress` weight of 3.0 gives credit when the pen gets closer to the target from one step to the next. It leaves the angle, alignment, and drop weights intact. The [refined recipe](recipes/refined.json) held 6 of 16 targets, including two of the eight 12° targets. The [second-round selection](round-2.md) retained that recipe as the winner. Its checkpoint and the standard checkpoint were [recorded before final testing](frozen-comparison.json).

| Selection trials | Held targets | Drops | Mean final angle error |
| --- | ---: | ---: | ---: |
| Standard | 3/16 | 0/16 | 7.57° |
| Axis and hold | 5/16 | 0/16 | 6.93° |
| Native and progress | 3/16 | 0/16 | 7.78° |
| Refined | 6/16 | 0/16 | 6.85° |

## Final results on the same 24 unseen trials

| Reward | Held targets | Drops | Mean final angle error |
| --- | ---: | ---: | ---: |
| Standard | 5/24 | 0/24 | 6.89° |
| Refined Eureka recipe | 8/24 | 0/24 | 6.94° |

The refined recipe added four holds and lost one compared with the standard policy. It held 5 of 12 at 8° and 3 of 12 at 12°. The standard policy held 3 of 12 and 2 of 12, respectively. The improvement was in sustained holds. Average angle error was similar, with the refined recipe about 0.05° higher. Both policies kept the pen above the drop cutoff in every test trial.

This comparison used one training seed and one simulated hand task. The adapted search used 614,400 training steps across three candidate runs, alongside the standard policy's existing 204,800 steps. Each candidate had the same training budget as the standard policy. The first 24 final trials have now been used for this comparison.

[Paired final trials](held-out-trials.csv) · [Selection trials](selection-trials.csv) · [Training and reward traces](training-progress.csv) · [Adapted policy](policy.zip) · [Side-by-side replay for held-out seed 4007](paired-pen-turn.mp4)

## Replication

The fixed refined reward also held more targets than the standard reward in all three new training seeds on 48 fresh test turns. [Per-seed results and protocol](multi-seed/summary.md)

## Run one candidate

Run these commands from the repository root after [setting up the local environment](../README.md#set-up-on-a-mac). Give each training run a new output directory.

```sh
.venv/bin/python train_pen.py train --goal-features --seed 19 \
  --reward-spec eureka-comparison/recipes/axis-and-hold.json \
  --out runs/repeat-axis-and-hold
.venv/bin/python train_pen.py evaluate \
  --policy runs/repeat-axis-and-hold/best.zip --split selection \
  --out runs/repeat-axis-and-hold/selection.csv
.venv/bin/python eureka_search.py runs/repeat-axis-and-hold
```
