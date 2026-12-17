# Shadow Hand Pen Lab

## Portfolio case study

Can a simulated five-finger hand turn a pen toward a target and keep its grip when the measurements become unreliable? This project trains PPO policies for 8° and 12° turns in MuJoCo, then tests frozen policies on matched starting grasps and goals. A successful hold requires the pen to stay within 5° of the target and in contact for the final ten simulator steps, with zero drops during the trial.

![Two matched Shadow Hand replays with a shaded 5-degree target guide and a meter for 3D angle error. The standard reward keeps its grip but misses at 6.6 degrees. The refined reward holds at 2.5 degrees. In the slippery-grip replay, the dry-grip policy drops the pen and the varied-grip policy holds it.](eureka-comparison/paired-pen-turn.gif)

The GIF replays two selected **12° turns** from the benchmarks, each from the same starting grasp within its pair. In the reward comparison (reset seed 6046), the standard policy finishes **6.62°** from the target and the refined policy holds at **2.46°**. In the slippery-grip comparison (reset seed 8079), the dry-grip policy drops the pen while the varied-grip policy holds at **2.77°**. Across all 96 turns at that friction setting, varied-grip training reduced drops from **6 to 0** and held fewer targets (**18 vs. 24**). [Grip benchmark and reproduction](experiments/contact/README.md#training-for-changing-grip)

The shaded tips show the 5° window in the camera view. The meter uses the full 3D angle error. Each square tracks one recent step and turns green when the pen is in contact and within 5° with no drop. A hold requires all ten squares to be green at the end.

- **Reward design.** ChatGPT proposed reward recipes with fixed terms, and a local port of Eureka’s feedback and selection logic ranked the candidates. The refined recipe held **60 of 144** targets versus **21 of 144** for Farama’s standard reward, leading in all three matched training seed pairs. Neither group dropped the pen. [Per-seed results and reproduction](eureka-comparison/multi-seed/summary.md) · [Reward adaptation and attribution](eureka-comparison/README.md) · [Initial standard-versus-refined replay](eureka-comparison/paired-pen-turn.mp4)
- **Sensor robustness.** Both groups used the refined reward and the same PPO training budget. Injecting telemetry faults during training raised holds from **14 to 24 out of 144** in the harshest held-out profile. Across all six disturbed profiles, holds fell from **229 to 160 out of 864**. The improvement was specific to the combined stress profile. [All 2,016 trial scores, six checkpoints, and reproduction](experiments/pose/augmentation/README.md)

![Hold rates for the reward comparison and both telemetry comparisons, with the number of successful holds and total turns labeled beside each bar.](experiments/portfolio-results.png)

These results cover small simulated turns across three training seeds and the specific faults tested. Start with [Mac setup](#set-up-on-a-mac) to re-score the archived checkpoints.

## Open the simulation

Double-click `Open Pen Simulator.command` in Finder to watch the turn in MuJoCo. Drag to orbit, scroll to zoom, and close the viewer when finished. The solid pen is the simulated object. The translucent pen at the side shows the target direction.

The simulation uses Farama's `HandManipulatePenRotate-v1` environment, which gives the five-finger Shadow Hand 20 position commands. Everything runs locally on the Mac. [Environment documentation](https://robotics.farama.org/main/envs/shadow_dexterous_hand/manipulate_pen/)

## What the first test shows

- **Scripted turn.** In starting pose 7, fixed finger positions reduced the pen's long-axis error from **6.08° to 2.87°** while the wrist commands stayed fixed. The pen stayed in contact with the hand and within 5° of the target for the final 10 simulator steps. This demonstration replays one starting pose that was used to select the commands.
- **Neutral baseline.** On 20 ordinary target draws starting at seed 1000, leaving all commands at their midpoint held the target in **0 of 20** trials, with **0 drops** and a mean final angular error of **81.32°**. These are full benchmark targets. The small scripted turn has a separate starting pose and target.

A held target means the pen is within 5° and in contact with the hand on each of the last 10 steps. A trial counts as a drop if the pen center falls below 4 cm at any point.

## How the code works

1. `reset_demo` puts the hand and pen in a repeatable starting pose. It rotates the target direction a small amount away from the pen's starting direction.
2. `finger_commands` maps named joints to positions. `measure` ramps toward those positions gradually, steps the simulator, and reads back the pen's pose and physical contacts at each step.
3. `axis_error` measures the angle between the pen and target directions in degrees. The baseline calls the same measurement code on the simulator's ordinary goal draws with neutral commands.

## Set up on a Mac

From the repository root, create a Python 3.12 environment with `uv` and install the pinned simulator and training packages.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r training-requirements.txt
```

Run the following commands from the repository root.

## Run the measurements

```sh
.venv/bin/python pen_lab.py
.venv/bin/python pen_lab.py --baseline 20 --seed 1000
```

## Matched small-turn benchmark

`pen_benchmark.py` gives each starting grasp a target exactly 8° or 12° from the pen's starting direction. The targets are evenly balanced across four directions. [The trial plan](pen_trials.py) defines separate reset seeds for development (8 turns), reward selection (16), the original final test (24), and the replication (48). Eureka requires the full selection split when it ranks reward candidates.

The neutral controller held **0 of 8** development targets, with **0 drops** and a **10.17°** mean final angular error. See [the per-trial results](development-baseline.csv). Reserve the final test trials until the reward selection rules and policies are fixed.

```sh
.venv/bin/python pen_benchmark.py --split development
```

## Standard-reward training

Two CPU PPO runs completed 204,800 simulator steps each with seed 19. Both used Farama's dense rotation reward, the same 8° and 12° target distribution, and four synchronous environments. The neural policy commanded 18 finger actuators while the two wrist commands stayed at their midpoints. The second policy also received the direction of the target relative to the current pen axis, computed from the same pose readings. [Farama rewards](https://robotics.farama.org/envs/shadow_dexterous_hand/manipulate_pen/#rewards) · [PPO implementation](https://stable-baselines3.readthedocs.io/en/v2.9.0/modules/ppo.html)

| Policy | Targets held | Drops | Mean final angle error |
| --- | ---: | ---: | ---: |
| Neutral commands | 1 / 16 | 0 / 16 | 10.07° |
| PPO with raw observations | 1 / 16 | 0 / 16 | 10.86° |
| PPO with pen-relative goal | 3 / 16 | 0 / 16 | 7.57° |

All three controllers saw the same 16 trials in the selection split, after choosing PPO checkpoints on the development split. All of the strongest policy's holds were on 8° turns. On a separate check, each identical grasp received opposite targets. The trained policy moved the pen at least 2° toward both requested directions without dropping in 5 of 8 pairs. Neutral commands scored 0 of 8. In the recorded successful rollout, target error fell from 8.00° to 1.54°. The pen axis rotated 6.48° relative to the palm while the palm itself rotated 0.06°.

The result shows goal-dependent turning in one training seed. This checkpoint is the standard-reward control in the [paired Eureka comparison](eureka-comparison/README.md).

[Saved policy](standard-reward/policy.zip) · [Replay](standard-reward/trained-pen-turn.mp4) · [Training curves](standard-reward/training-curve.png) · [Individual paired trials](standard-reward/paired-evaluation.csv) · [Opposite-goal check](standard-reward/opposite-goals.csv)

### Read the implementation

- `SmallTurns` in `train_pen.py` resets the simulator, sets a small target relative to the actual starting pose, and passes finger positions into the standard environment. The reward comes directly from that environment.
- `add_relative_turn` expresses the goal axis in the pen's current coordinate frame. PPO gets the same simulated position and orientation data plus this explicit direction to move.
- `train` updates the policy over many short rollouts and scores saved versions on the development trials. `score_trials` in `pen_benchmark.py` always uses the same starting seeds and target angles. `measure_controller` in `pen_lab.py` measures geometric angle and contact independently of the reward.
- `check_pen_direction.py` runs opposite goals from identical starting grasps. It projects the final pen motion onto each requested direction so motion toward one target can be distinguished from drifting the same way regardless of the target.

Omit `--goal-features` to reproduce the raw-observation run.

```sh
mkdir -p runs
.venv/bin/python train_pen.py train --goal-features --seed 19 --out runs/pen-relative-new-run
.venv/bin/python train_pen.py evaluate --policy standard-reward/policy.zip --split selection --out runs/pen-evaluation.csv
.venv/bin/python check_pen_direction.py --policy standard-reward/policy.zip --out runs/pen-opposite-evaluation.csv
```

## Verify a change

The local checks exercise the hold and drop rules, validate the reward-selection trials, and compare real MuJoCo rollouts under both rewards. The feature map below shows how to exercise each path. [Lauren Tan’s talk on verification](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=580s)

```sh
.venv/bin/python -m unittest discover -v
```

| When a change affects… | Run | Check |
| --- | --- | --- |
| The first turn demo | [Open Pen Simulator.command](Open%20Pen%20Simulator.command) or `pen_lab.py` | The pen turns toward the ghost pen with fixed wrist commands. |
| Policy training | `train_pen.py train` | Development scores and the checkpoint written to `best.zip`. |
| Reward comparison | `train_pen.py evaluate` and `eureka_search.py` | Match the trial IDs, then compare holds, drops, and final angles. |
| The policy replay | `replay_policy.py` | The caption agrees with the matching evaluation row. |
| Pose telemetry | `run_pen_pose.py` | Compare held targets on the same turns and check how old the readings were. |
| Grip and surface conditions | `run_pen_contact.py` | Check held targets, drops, and the pen–hand friction applied in MuJoCo. |
| Camera measurements | `pen_camera_benchmark.py` and `run_pen_camera_control.py` | Check marker coverage, angle error, and held targets with RGB measurements in the control loop. |

For a recorded end-to-end check, replay the original test turn that the refined policy held.

```sh
.venv/bin/python replay_policy.py --policy eureka-comparison/policy.zip \
  --split test --seed 4007 --out runs/verified-pen-turn.mp4
```

## Reward-design experiment

The local Eureka adaptation is in the [Eureka comparison](eureka-comparison/README.md). It completed two rounds and a final comparison on 24 paired trials. The refined reward held 8 targets, compared with 5 for the standard reward. Both had zero drops and similar mean final angle error.

The fixed refined reward won all three new training pairs. It held 60 of 144 targets across those pairs, compared with 21 for the standard reward, with zero drops for either policy. [Replication results](eureka-comparison/multi-seed/summary.md)

## Disturbance experiments

- [Pose telemetry](experiments/pose/README.md) covers measurement jitter, calibration offsets, delay, and intermittent outages. The simulator's true pose and contact determine the score.
- [Grip and surface conditions](experiments/contact/README.md) vary friction in MuJoCo pen–hand contacts. The presets approximate slick or contaminated surfaces.
- [Camera measurements](experiments/camera/README.md) use rendered RGB views under varied lights, plus image-plane proxies for lens dust, droplets, and glare. A task lamp changes the rendered scene.

The experiments reserve separate reset seeds for development and final testing.
