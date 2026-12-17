# Closed-loop control with rendered pen tracking

One roll-free policy trained for 204,800 simulator steps at training seed 23. It received hand encoders and pen center/axis features with synthetic telemetry faults. This test replaces the pen features with estimates from three rendered RGB views. Every condition repeats the same 16 new turns.

| Condition | Targets held | Drops | Mean final error | Valid camera readings |
| --- | ---: | ---: | ---: | ---: |
| truth | 2/16 | 0 | 7.99° | — |
| day | 2/16 | 0 | 7.96° | 1600/1600 |
| night | 0/16 | 0 | 9.92° | 0/1600 |
| night_task_lamp | 2/16 | 0 | 7.96° | 1600/1600 |
| droplets | 1/16 | 0 | 7.94° | 1600/1600 |

The truth reference feeds the same encoder from simulator pose. RGB cases use rendered pixels, known camera calibration, the given task target and hand encoders. If both markers cannot be triangulated, the policy receives a missing flag and the age of its last estimate. The task lamp is a scene light. The droplets alter rendered pixels.

Run `.venv/bin/python run_pen_camera_control.py --split camera_control_test --policy 23 axis_augmented experiments/camera/closed-loop/axis-policy.zip --out runs/pen-camera-control-repeat` from the repository root.

[Individual turns](trials.csv) · [Test design](design.json) · [Training setup](training.json)
