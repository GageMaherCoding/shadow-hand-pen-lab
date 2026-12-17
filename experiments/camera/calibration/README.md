# Shadow Hand camera mount shifts

One camera moves around the work area as if a 0.43 m support arm were nudged. A 2° azimuth offset moved the camera center 10.6 mm. A 5° offset moved it 26.5 mm. The camera continued to aim at the same work area. MuJoCo rendered each changed viewpoint, then the estimator used its old calibration or the calibration for its new position. The remaining cameras stayed fixed.

Each condition measured the same 64 simulator states from 16 refined-PPO trajectories on fresh reset seeds 9150–9165. Camera estimates were evaluated against the true pen pose. The PPO trajectories used their existing state observations.

| Camera geometry | Valid estimates | Median axis error | Median center error |
| --- | ---: | ---: | ---: |
| Nominal, three views | 64/64 | 0.085° | 2.142 mm |
| 2° shift, stale calibration, three views | 64/64 | 0.828° | 1.911 mm |
| 2° shift, stale calibration, two views | 64/64 | 1.566° | 2.198 mm |
| 2° shift, updated calibration | 64/64 | 0.075° | 2.168 mm |
| 2° shift, use the two fixed cameras | 57/64 | 0.101° | 1.706 mm |
| 5° shift, stale calibration, three views | 57/64 | 0.101° | 1.706 mm |
| 5° shift, stale calibration, two views | 0/64 | — | — |
| 5° shift, updated calibration | 64/64 | 0.082° | 2.189 mm |
| 5° shift, use the two fixed cameras | 57/64 | 0.101° | 1.706 mm |

The 2° shift introduced angular bias while coverage held. At 5°, the two-view rig rejected all samples with stale calibration because the observations did not agree. The three-view rig retained 57 samples, matching the coverage from the two fixed cameras. Using the simulated calibration of the moved camera restored all 64 estimates. The setup does not include an automatic calibration routine.

For this check, an estimate with confidence at least 0.60 and error above 5° or 10 mm counts as confidently outside tolerance. No sample met that condition. The score measures view agreement and reprojection error. It has no probabilistic calibration. [Per-frame estimates](frames.csv) · [Setup and metrics](summary.json)

```sh
.venv/bin/python -m unittest -v test_pen_camera_calibration
.venv/bin/python pen_camera_calibration.py --out runs/camera-calibration-check
```
