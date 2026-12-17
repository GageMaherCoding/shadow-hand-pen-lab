# Training with pen telemetry faults

Both groups used the same Eureka reward, PPO configuration and 204,800 CPU simulator steps. The comparison uses the final checkpoints of three matched training seeds. The augmented policies saw a mix of clean observations and five fault profiles. The combined stress profile was reserved for testing.

The primary outcome is the number of true holds across the six disturbed profiles. Each profile uses the same 48 fresh 8° and 12° turns. Counts are paired by training seed, profile and test turn. The clean condition is reported separately.

| Training seed | Clean-trained holds under faults | Augmented holds under faults | Difference |
| --- | ---: | ---: | ---: |
| 23 | 75/288 | 49/288 | -26 |
| 41 | 82/288 | 70/288 | -12 |
| 67 | 72/288 | 41/288 | -31 |
| All seeds | 229/864 | 160/864 | -69 |

| Test profile | Clean-trained holds | Augmented holds | Drops (clean / augmented) | Mean final angle (clean / augmented) |
| --- | ---: | ---: | ---: | ---: |
| clean | 46/144 | 26/144 | 0 / 0 | 6.54° / 8.16° |
| jitter | 44/144 | 30/144 | 0 / 0 | 7.37° / 8.25° |
| calibration | 46/144 | 30/144 | 0 / 0 | 6.78° / 7.97° |
| delay | 47/144 | 20/144 | 0 / 0 | 6.56° / 8.14° |
| outages | 46/144 | 24/144 | 0 / 0 | 6.50° / 8.15° |
| mixed | 32/144 | 32/144 | 0 / 0 | 7.50° / 8.19° |
| stress | 14/144 | 24/144 | 0 / 0 | 8.59° / 8.94° |

Pose jitter and bias affect the reported pen pose. Latency and outages also age the reported pen twist. The actuator commands respond to the disturbed measurements, while the reward and benchmark use the unmodified simulator state.

## Reproduce from the frozen checkpoints

From the repository root, follow [Mac setup](../../../README.md#set-up-on-a-mac) and run the existing evaluator with all six policies. The `pose_test` split starts at reset seed 7100. The command runs all seven profiles, including the clean comparison and the held-out stress profile, for 2,016 rollouts total. It writes the refreshed trial scores, summary, and design into a new directory.

```sh
evidence=experiments/pose/augmentation
rescore_dir="$(mktemp -d "${TMPDIR:-/tmp}/shadow-pose.XXXXXX")"
.venv/bin/python -B run_pen_pose.py --split pose_test \
  --policy 23 clean_trained "$evidence/checkpoints/seed-23/clean-trained.zip" \
  --policy 23 augmented "$evidence/checkpoints/seed-23/augmented.zip" \
  --policy 41 clean_trained "$evidence/checkpoints/seed-41/clean-trained.zip" \
  --policy 41 augmented "$evidence/checkpoints/seed-41/augmented.zip" \
  --policy 67 clean_trained "$evidence/checkpoints/seed-67/clean-trained.zip" \
  --policy 67 augmented "$evidence/checkpoints/seed-67/augmented.zip" \
  --out "$rescore_dir/results"
cmp "$evidence/trials.csv" "$rescore_dir/results/trials.csv"
cmp "$evidence/summary.csv" "$rescore_dir/results/summary.csv"
```

The stored checkpoint filenames identify the training seed and treatment. The SHA-256 values in the original design identify the same archives under their run-time names.

[Frozen training protocol](protocol.json) · [Test design and checkpoint hashes](design.json) · [Individual trials](trials.csv) · [Summary CSV](summary.csv) · [Saved policies](checkpoints)
