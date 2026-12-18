# Shadow Hand Pen Lab

This project trains a five-finger Shadow Hand in MuJoCo to turn a pen inside its grasp and hold a requested orientation. A PPO policy issues 18 finger commands while both wrist commands stay at their midpoints. The experiment compares reward designs on the same starting grasps and goals, then measures how the learned policies respond to sensor and grip faults.

**Main result.** A fixed refined reward increased successful holds from **21 to 60 of 144 paired evaluations** across three independently trained policy pairs. Mean final angle error fell from **7.81° to 6.34°**. Neither reward dropped the pen in this matched test. [Raw trials and replication protocol](eureka-comparison/multi-seed/summary.md)

![Two matched Shadow Hand replays with a shaded 5-degree target guide and a meter for 3D angle error. The standard reward keeps its grip but misses at 6.6 degrees. The refined reward holds at 2.5 degrees. In the slippery-grip replay, the dry-grip policy drops the pen and the varied-grip policy holds it.](eureka-comparison/paired-pen-turn.gif)

The GIF shows two selected **12° turns**. In the reward comparison, the standard policy keeps contact at **6.62°** error and the refined policy holds at **2.46°**. In the slippery-grip comparison, the dry-grip policy drops the pen while the varied-grip policy holds at **2.77°**. [Reward trial 6046](eureka-comparison/multi-seed/paired-trials.csv) · [Grip trial 8079](experiments/contact/continuation/trials.csv)

## What counts as success

A **hold** requires hand contact and a 3D pen-axis error of at most 5° at every step of the final ten-step window. A **drop** occurs if the pen center falls below 4 cm at any point and disqualifies the hold. A policy can keep its grip and still miss the angle or duration criterion. Mean final angle error measures precision separately. All three metrics come from simulator state and contacts. [Scoring implementation](pen_lab.py)

The shaded tips in the GIF show the target window in the camera view. The meter shows the full 3D angle error. Each square tracks one recent step, and all ten squares must be green at the end for a successful hold.

## Set up on a Mac

From a fresh checkout, create a Python 3.12 environment with [uv](https://docs.astral.sh/uv/) and install the pinned simulator and training packages. These commands use CPU inference and run without opening a viewer.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r training-requirements.txt
.venv/bin/python verify_pen_replication.py
```

The verification command checks the six checkpoint hashes and replays all **288 policy rollouts**, then compares each hold, drop, and final angle with the archived trial. The expected output is **21/144** standard holds, **60/144** refined holds, and zero drops for both. On Apple Silicon, the test suite also runs headlessly with `.venv/bin/python -m unittest discover -v`.

## Standard-reward training

The first experiment tested **how the target was represented**. Two CPU PPO runs used Farama's dense rotation reward, seed 19, 204,800 simulator steps, the same 8° and 12° target distribution, and four synchronous environments. The second policy also received the target direction expressed in the pen's current coordinate frame. This feature makes the direction to turn explicit using pose readings the original policy already receives. [Feature implementation](train_pen.py) · [Farama environment and reward](https://robotics.farama.org/envs/shadow_dexterous_hand/manipulate_pen/#rewards) · [PPO implementation](https://stable-baselines3.readthedocs.io/en/v2.9.0/modules/ppo.html)

| Policy | Targets held | Drops | Mean final angle error |
| --- | ---: | ---: | ---: |
| Neutral commands | 1 / 16 | 0 / 16 | 10.07° |
| PPO with raw observations | 1 / 16 | 0 / 16 | 10.86° |
| PPO with pen-relative goal | 3 / 16 | 0 / 16 | 7.57° |

All three controllers saw the same 16 trials in the selection split, after choosing PPO checkpoints on a separate development split. The relative-goal policy held three targets, all at 8°, and had the smallest average error. This one training seed is an early feature comparison. It motivates using the same relative-goal observation in both arms of the final reward experiment.

A separate opposite-goal check tested whether turning responds to the target. From identical grasps, the learned policy moved the pen at least 2° in both requested directions in **5 of 8** pairs, while neutral commands did so in **0 of 8**. In one successful rollout the pen axis turned 6.48° relative to the palm, which turned 0.06°.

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

## Reward-design experiment

The final comparison tested **what the policy was rewarded for**. It held the goal-relative observations, PPO settings, and training budget fixed. ChatGPT proposed bounded reward recipes, and a local port of Eureka's feedback and selection logic ranked candidates on the selection trials. The refined recipe rewards progress toward the desired pen angle, rewards alignment while maintaining contact, and penalizes drops. After the recipe was frozen, we trained three new matched policy pairs and re-scored them on the same 48 held-out turns per pair. [Reward adaptation and attribution](eureka-comparison/README.md) · [Trial plan](pen_trials.py)

| Goal angle | Standard holds | Refined holds |
| --- | ---: | ---: |
| 8° | 15 / 72 | 39 / 72 |
| 12° | 6 / 72 | 21 / 72 |
| **Total** | **21 / 144** | **60 / 144** |

The refined recipe led in all three independently trained pairs. These are repeated tests of the same 48 held-out goals across three seeds. The 12° result still leaves 51 of 72 turns unheld, which gives a concrete baseline for extending turn range. [Per-seed results and reproduction](eureka-comparison/multi-seed/summary.md) · [Initial standard-versus-refined replay](eureka-comparison/paired-pen-turn.mp4)

## Wider-turn follow-up

We continued all three refined checkpoints with either fixed 8°/12°/20° goals or progressively wider goals. Both treatments used **65,536 additional steps per policy**. At 12°, the starting policies held **21 of 72** targets and both continuations held **20 of 72**. At 20°, every treatment held **0 of 72**, with zero drops. The 8° waypoint pilot also held **0 of 48** 20° targets on fresh grasps, matching its direct-goal control. [Protocols, checkpoints, trial records, and commands](experiments/curriculum/README.md)

## Disturbance experiments

- **Pose telemetry.** With reward and training budget held fixed, training on faults increased holds from **14 to 24 of 144** in the harshest held-out profile. Across all six disturbed profiles, holds fell from **229 to 160 of 864**. [All 2,016 scores, six checkpoints, and commands](experiments/pose/augmentation/README.md)
- **Slippery grip.** Under the held-out friction setting shown in the GIF, varying friction during continuation reduced drops from **6 to 0 of 96** and reduced successful holds from **24 to 18 of 96**. [Grip benchmark](experiments/contact/README.md#training-for-changing-grip)
- **Camera measurements.** Rendered RGB views test marker-based pose tracking under illumination changes, dust, droplets, and glare. The camera-driven policy is also evaluated in the control loop. [Camera experiments](experiments/camera/README.md)

![Hold rates for the reward comparison and both telemetry comparisons, with the number of successful holds and total turns labeled beside each bar.](experiments/portfolio-results.png)

## Open the simulation

Double-click [Open Pen Simulator.command](Open%20Pen%20Simulator.command) in Finder. Drag to orbit, scroll to zoom, and close the viewer when finished. The solid pen is the object and the translucent pen shows the target direction.

The scripted diagnostic demo starts from a selected grasp and sends fixed finger commands. Its pen-axis error falls from **6.08° to 2.87°**. Neutral commands hold **0 of 20** tasks on Farama's ordinary target draws, which use a different target distribution from the 8° and 12° benchmark. The matched small-turn development set gives neutral commands **0 of 8** holds and a **10.17°** mean final angle error. [Development scores](development-baseline.csv)

```sh
.venv/bin/python pen_lab.py
.venv/bin/python pen_lab.py --baseline 20 --seed 1000
.venv/bin/python pen_benchmark.py --split development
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
| Wider-turn continuation | `train_pen_curriculum.py` | Both treatments receive the same PPO step budget and use the same held-out goals. |
| Pose telemetry | `run_pen_pose.py` | Compare held targets on the same turns and check how old the readings were. |
| Grip and surface conditions | `run_pen_contact.py` | Check held targets, drops, and the pen–hand friction applied in MuJoCo. |
| Camera measurements | `pen_camera_benchmark.py` and `run_pen_camera_control.py` | Check marker coverage, angle error, and held targets with RGB measurements in the control loop. |

For a recorded end-to-end check, replay the original test turn that the refined policy held.

```sh
.venv/bin/python replay_policy.py --policy eureka-comparison/policy.zip \
  --split test --seed 4007 --out runs/verified-pen-turn.mp4
```

## Scope and credits

Results describe MuJoCo rollouts on controlled pen turns and simulated faults. The starting grasps and goal angles are specified in each benchmark protocol. The work builds on Farama's `HandManipulatePenRotate-v1`, MuJoCo, and Stable-Baselines3. The Eureka port retains its [original license notice](LICENSE-Eureka.txt) and [pinned source attribution](eureka-comparison/README.md#what-came-from-eureka).
