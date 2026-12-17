# Pen grip under contact disturbances

The simulator starts every paired rollout from the same settled dry grasp. It then applies the contact condition to the pen and fingers. The controller receives the resulting simulated pose, and the standard evaluator scores physical contact, angular error, and drops.

Water-film presets reduce tangential and twisting friction across the pen–hand interface. The powder preset lowers grip at the thumb and index finger. The grit preset increases grip at the palm and little-finger base. They are controlled contact proxies, with multipliers chosen to probe sensitivity. Contact dimensions, solver properties, and unrelated contacts keep their original values. [MuJoCo contact rules at 3.10.0](https://github.com/google-deepmind/mujoco/blob/3.10.0/doc/modeling.rst#contact-parameters)

## Frozen-policy benchmark

Each of the six original checkpoints ran the same 32 turns, with simulator reset seeds 8000–8031 balanced across 8° and 12° targets and four directions. Each reward column pools the same 32 cases across its three training seeds.

| Contact condition | Standard holds | Refined holds | Standard drops | Refined drops |
| --- | ---: | ---: | ---: | ---: |
| Dry | 20/96 | 41/96 | 0/96 | 0/96 |
| Water film, 80% of original friction | 17/96 | 36/96 | 0/96 | 0/96 |
| Water film, 55% | 13/96 | 30/96 | 0/96 | 0/96 |
| Water film, 30% | 1/96 | 4/96 | 45/96 | 24/96 |
| Powdery thumb and index, 50% | 16/96 | 40/96 | 0/96 | 0/96 |
| Gritty palm and little-finger base, 135% | 21/96 | 43/96 | 0/96 | 0/96 |

The lowest-friction condition increased drops in every training seed. The refined policies kept a relative advantage but held only four targets across the three runs. The local powder and grit perturbations had smaller effects at these settings. [Per-seed scores](benchmark/summary.csv) · [Paired trials](benchmark/trials.csv) · [Protocol](benchmark/design.json)

The replay uses the same refined checkpoint for seed 8003. The dry pen reached 1.87° error and held, with active pen–hand contact on all 100 steps. With heavy water-film friction, active contact fell to 17 steps, the pen dropped after 0.88 s, and final angle error was 16.46°. This is the first matched trial for checkpoint 23 where dry held and heavy water film dropped. [Side-by-side replay](benchmark/dry-vs-heavy-water-film.mp4) · [Per-step contact forces and pen height](benchmark/replay-contact-trace.csv)

## Wet grip and pose telemetry together

This 2×2 comparison crosses dry or 55% pen friction with clean or mixed pose telemetry. The mixed settings perturb pose estimates and delay some readings. The six fixed checkpoints ran 16 additional matched turns with reset seeds 8032–8047. The telemetry sequence for each turn is shared across both contact conditions.

| Contact | Telemetry | Standard holds | Refined holds | Refined drops |
| --- | --- | ---: | ---: | ---: |
| Dry | Clean | 10/48 | 21/48 | 0/48 |
| Dry | Mixed | 7/48 | 18/48 | 0/48 |
| 55% friction | Clean | 6/48 | 13/48 | 0/48 |
| 55% friction | Mixed | 8/48 | 7/48 | 1/48 |

For the refined checkpoints, the telemetry faults cost three holds on dry contacts and six on wet contacts. The difference of these paired changes was three fewer holds under the wet setting. Standard checkpoints held few targets in every cell and dropped zero pens. These are descriptive paired results from three training seeds. [Protocol](combined/design.json) · [Per-seed scores](combined/summary.csv) · [Raw trials](combined/trials.csv) · [Paired effects](combined/interactions.csv)

## Training for changing grip

Two frozen refined checkpoints each branched into dry continuation and continuation with a uniformly sampled grip condition at every episode reset. Both branches inherited the same checkpoint, optimizer, and continuation seed and ran 81,920 more PPO steps. The final checkpoints were frozen before scoring on 48 new turns per starting checkpoint (8048–8095). The wet test settings use an unseen 42% full-pen friction and 38% friction on the thumb and palm region.

| Checkpoint | Dry holds | 42% full-pen holds | 42% full-pen drops | Damp thumb and palm holds |
| --- | ---: | ---: | ---: | ---: |
| Starting refined | 36/96 | 13/96 | 2/96 | 35/96 |
| Dry continuation | 36/96 | 24/96 | 6/96 | 36/96 |
| Contact randomization | 39/96 | 18/96 | 0/96 | 39/96 |

Compared with dry continuation, contact randomization eliminated six drops in the unseen full-pen challenge and held six fewer targets there. It held three additional targets on dry and damp-patch turns. The drop difference came from starting seed 41. Both randomized checkpoints scored fewer full-pen holds than their own dry continuation. Dry and damp-patch testing recorded zero drops in all arms. [Protocol](continuation/design.json) · [Per-seed scores](continuation/summary.csv) · [Raw trials](continuation/trials.csv) · [Checkpoint hashes](continuation/frozen-checkpoints.json)

## Reproduce

Run from the repository root.

```sh
.venv/bin/python -m unittest -v test_pen_contact
.venv/bin/python run_pen_contact.py --out runs/contact-benchmark
.venv/bin/python replay_pen_contact.py --policy eureka-comparison/multi-seed/checkpoints/seed-23/refined.zip \
  --seed 8003 --condition water_film_heavy --out runs/dry-vs-heavy-water-film.mp4 \
  --trace runs/replay-contact-trace.csv
.venv/bin/python run_pen_contact_pose.py --out runs/contact-combined
.venv/bin/python train_pen_contact.py --out runs/contact-continuation
```

The checks verify exact dry reset and trajectory parity, equivalent nominal contact-pair physics, actual effective friction at runtime, contact scope, and independence after reset.
