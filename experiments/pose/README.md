# Pen pose telemetry

The controller receives hand encoders and a pen reading. The benchmark follows the true MuJoCo pen pose and contacts to score the turn. The sensor adapter updates both copies of the reported pen pose in the original policy input. Delay and outages also age the reported pen twist. The commanded target stays available to the controller.

| Profile | Measurement condition |
| --- | --- |
| Clean | Current simulator telemetry, used for parity and reference. |
| Jitter | Independent 2° per-axis attitude jitter and 1 mm per-axis position jitter. |
| Calibration | An episode-long 5° offset with a seeded direction. |
| Delay | Two control steps of latency, equivalent to 80 ms. |
| Outages | Five-step stale-sample bursts that start with 6% per-step probability while reception is healthy. |
| Mixed | Jitter, a 3° calibration offset, one step of delay, and four-step outages. |
| Stress | Stronger combined fault reserved from training. |

Each condition uses the same starting poses, goals, and sensor random seeds across the compared policies. These levels are experimental inputs for a simulated control study.

The [final telemetry augmentation study](augmentation/README.md) compares three pairs of clean-trained and fault-trained checkpoints on 2,016 held-out rollouts. It includes the frozen checkpoints, trial data, and full re-score command.

The [fixed-policy development benchmark](development/README.md) records 864 matched trials. From the repository root, reproduce it with:

```sh
.venv/bin/python run_pen_pose.py --split pose_development \
  --profiles clean jitter calibration delay outages mixed --out runs/pose-fixed-check
```

For a new training run with injected faults, use a fresh output directory. This command keeps the Eureka reward fixed and chooses snapshots using the 24 development starts under the clean and mixed profiles.

```sh
.venv/bin/python train_pen.py train --goal-features --seed 23 \
  --reward-spec eureka-comparison/recipes/refined.json \
  --pose-train clean jitter calibration delay outages mixed \
  --pose-validate clean mixed --out runs/refined-pose-23
```

An axis-compatible policy uses `--axis-features`. It receives the measured 3D pen center and directed axis, finite differences of successive measurements, their age, and the hand encoders. When RGB tracking fails, the encoder retains the last measurement and marks it stale. The closed-loop camera runner uses this encoder with no access to the hidden pen pose or twist.
