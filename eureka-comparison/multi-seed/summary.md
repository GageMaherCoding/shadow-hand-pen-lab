# Shadow Hand reward replication

The Eureka reward held more targets in 3 of 3 new training seeds. It tied on 0 and held fewer targets on 0.

Each policy trained locally for 204,800 CPU simulator steps with the same PPO settings. The Eureka recipe stayed fixed. The development trials selected each policy checkpoint. The original seed 19 helped select the Eureka recipe and is excluded from this follow-up.

Both policies saw the same 48 fresh test turns per training seed, with an equal number of 8° and 12° targets across the four turn directions. A hold requires contact and a pen-axis error within 5° on each of the final ten simulator steps, with no drop in the episode.

## By training seed

| Training seed | Standard holds | Eureka holds | Hold difference | Standard drops | Eureka drops | Standard mean final error | Eureka mean final error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 23 | 6/48 | 21/48 | +15 | 0/48 | 0/48 | 7.90° | 6.37° |
| 41 | 7/48 | 20/48 | +13 | 0/48 | 0/48 | 8.43° | 6.16° |
| 67 | 8/48 | 19/48 | +11 | 0/48 | 0/48 | 7.09° | 6.49° |
| **All three pairs** | 21/144 | 60/144 | +39 | 0/144 | 0/144 | 7.81° | 6.34° |

Across the paired evaluations, Eureka gained 42 holds the standard policy missed and missed 3 holds the standard policy made. The pooled row counts the same 48 test cases once per training pair. This comparison contains three independent training pairs.

## By target angle

| Target angle | Standard holds | Eureka holds | Hold difference | Standard drops | Eureka drops | Standard mean final error | Eureka mean final error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8° | 15/72 | 39/72 | +24 | 0/72 | 0/72 | 6.31° | 4.84° |
| 12° | 6/72 | 21/72 | +15 | 0/72 | 0/72 | 9.31° | 7.84° |

## Checkpoints selected on development trials

| Training seed | Standard step | Eureka step |
| --- | ---: | ---: |
| 23 | 163,840 | 143,360 |
| 41 | 184,320 | 204,800 |
| 67 | 204,800 | 204,800 |

## Re-run the saved policies

The [checkpoint folders](checkpoints) contain the standard and refined policies for each training seed. From the repository root, run the following command to score one checkpoint on the same 48 turns. Select the other reward or seed by changing the policy path.

```sh
mkdir -p runs
.venv/bin/python train_pen.py evaluate --split replication \
  --policy eureka-comparison/multi-seed/checkpoints/seed-23/refined.zip \
  --out runs/seed-23-refined.csv
```

[Paired trial data](paired-trials.csv) · [Fixed Eureka recipe](../recipes/refined.json) · [Scoring protocol](protocol.json) · [Checkpoint hashes](checkpoint-hashes.json)
