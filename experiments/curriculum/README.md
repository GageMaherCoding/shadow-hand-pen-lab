# Wider pen turns with equal PPO budgets

Can the refined-reward policy learn to turn the pen farther inside its starting grasp? This follow-up compares two ways of exposing the policy to larger angles, using the same goal-relative observations, reward function, training steps and initial checkpoint in each pair. Both wrist commands stay at their midpoints.

## Training and test protocol

Each condition starts from the archived refined policy and optimizer for training seed 23, 41, or 67. The two continuations inherit the same initial state and use the same seed (1,200 plus the original training seed), learning rate (0.0001), and **65,536 additional simulator steps**.

| Simulator steps | Fixed turn distribution | Progressive turn distribution |
| --- | --- | --- |
| First 8,192 | 8°, 12°, 20° | 8° |
| Next 24,576 | 8°, 12°, 20° | 8°, 12° |
| Last 32,768 | 8°, 12°, 20° | 8°, 12°, 20° |

At each reset the policy receives a uniformly sampled angle from the current phase and one of four directions. The schedules control the total simulator steps and differ in when and how frequently they sample each angle. The final continuation checkpoints are frozen before scoring. The starting checkpoint is also evaluated to measure the effect of additional training.

Every checkpoint sees the same 48 new grasps, with 24 each at 12° and 20° balanced across four turn directions. The 20° angle is outside the original starting policies' training distribution. The held-out test shares reset seeds across treatments and training pairs. A hold requires hand contact and 3D pen-axis error at most 5° at every step of the final ten-step window, with zero drops. A drop and final angular error are recorded separately.

## Results

| Treatment | 12° holds | 12° mean error | 20° holds | 20° mean error | Drops over both angles |
| --- | ---: | ---: | ---: | ---: | ---: |
| Starting policy | 21 / 72 | 7.40° | 0 / 72 | 14.66° | 0 / 144 |
| Fixed distribution | 20 / 72 | 7.40° | 0 / 72 | 14.43° | 0 / 144 |
| Progressive distribution | 20 / 72 | 7.42° | 0 / 72 | 14.32° | 0 / 144 |

The progressive training run slightly improved final angular accuracy for 20° goals. Every method missed the sustained-hold criterion at that angle. At 12° both schedules gained one hold for seed 41, lost two for seed 23, and tied the starting checkpoint for seed 67. With the tested schedule and budget, a larger target can be approached more closely while remaining outside the hold window. The benchmark describes a limit of the three tested policy groups in simulation.

## Reproduce

Run from the repository root after [setting up the Python environment](../../README.md#set-up-on-a-mac). To score the archived policies:

```sh
.venv/bin/python train_pen_curriculum.py \
  --checkpoints experiments/curriculum/checkpoints --out runs/curriculum-rescore
```

To train both schedules again with the recorded budget:

```sh
.venv/bin/python train_pen_curriculum.py --out runs/curriculum-retrain
```

[Protocol and checkpoint hashes](protocol.json) · [Per-condition summaries](summary.csv) · [Individual trials](trials.csv)

## Fixed-policy waypoint pilot

A second pilot tested whether the original three refined policies could chain familiar small turns without further training. The policy sees a moving intermediate orientation at most 8° away along the shortest turn toward the 20° goal. Only the goal supplied to the policy is changed. The evaluator scores the original 20° simulator goal, contact, and drops.

The two conditions share 16 fresh grasp seeds (9900–9915) per policy, balanced over four directions. Both conditions held **0 of 48** targets with zero drops. The mean final angle error was **14.50°** with the direct 20° goal and **14.66°** with the waypoint. On the tested starts, this simple way of chaining small goals did not extend the sustained turn range.

```sh
.venv/bin/python run_pen_waypoints.py --out runs/waypoint-replay
```

[Waypoint protocol](waypoints/protocol.json) · [Waypoint trial rows](waypoints/trials.csv) · [Waypoint summary](waypoints/summary.csv)
