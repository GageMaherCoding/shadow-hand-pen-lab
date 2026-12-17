# Shadow Hand camera disturbances

Three fixed MuJoCo RGB cameras estimate the center and directed long axis of a pen with magenta and yellow cap markers. The camera path uses the rendered pixels and the calibrated camera geometry. It rejects missing markers and inconsistent triangulation. The markers and lights live in the render scene, so they leave MuJoCo contact and motion unchanged. [MuJoCo scene visualization](https://mujoco.readthedocs.io/en/stable/programming/visualization.html) · [Spotlight parameters](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-light)

The refined PPO checkpoint generated 16 trajectories on reset seeds 9050–9065. Each camera condition measured the same simulator states at steps 0, 20, 50, and 100. Ground-truth pen poses supplied both the PPO observations and the reference for scoring camera estimates. The camera provides center and axis, while roll around the axis remains unobservable.

| Camera condition | Valid frames | Within 5° | Median axis error on valid frames | Median center error on valid frames |
| --- | ---: | ---: | ---: | ---: |
| Day | 64/64 | 64/64 | 0.106° | 2.151 mm |
| Day, two cameras | 64/64 | 64/64 | 0.106° | 2.547 mm |
| Dim, 12% scene light | 64/64 | 64/64 | 0.121° | 3.314 mm |
| Night, 4% scene light | 0/64 | 0/64 | — | — |
| Night, task spotlight | 64/64 | 64/64 | 0.141° | 3.835 mm |
| Dust on lenses | 64/64 | 64/64 | 0.149° | 2.024 mm |
| Droplets on lenses | 64/64 | 64/64 | 0.932° | 2.299 mm |
| Droplets, two cameras | 64/64 | 64/64 | 0.774° | 4.243 mm |
| Glare | 57/64 | 57/64 | 0.404° | 2.916 mm |
| Glare, two cameras | 57/64 | 57/64 | 0.146° | 2.996 mm |

In this scene the spotlight restored the measurement under night illumination. The third view improved median center accuracy under droplets, while the two-view estimate had lower median and 95th-percentile angular error under droplets and glare. Both rigs had the same coverage under the tested lens masks. The evaluation counts rejected frames against the 5° success rate and reports errors for accepted estimates separately. [Per-frame data](frames.csv) · [Setup and metrics](summary.json) · [Rendered comparison](same-view-conditions.png)

Illumination uses relative light scales at fixed exposure. The dust veil and specks, droplet distortion and bright edges, and glare bloom are fixed image-plane approximations. Results depend on marker placement, camera locations, and the simulated contaminant patterns.

The [camera mount experiment](calibration/README.md) measures how a small physical change to a camera pose affects triangulation when the old calibration is still in use.

```sh
.venv/bin/python -m unittest -v test_pen_camera
.venv/bin/python pen_camera_benchmark.py --out runs/camera-check
```
