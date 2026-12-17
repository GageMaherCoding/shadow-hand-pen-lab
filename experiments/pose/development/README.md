# Development benchmark for the fixed policies

This initial check used the six saved standard and Eureka checkpoints from the reward replication. Each checkpoint ran 24 matched development turns in each profile. Neither policy was retrained for this check.

| Condition | Standard holds | Eureka holds | Standard drops | Eureka drops |
| --- | ---: | ---: | ---: | ---: |
| clean | 6/72 | 33/72 | 0 | 0 |
| jitter | 17/72 | 26/72 | 0 | 0 |
| calibration | 14/72 | 27/72 | 0 | 0 |
| delay | 9/72 | 31/72 | 0 | 0 |
| outages | 6/72 | 31/72 | 0 | 0 |
| mixed | 18/72 | 25/72 | 0 | 0 |

[Individual turns](trials.csv) · [Per-seed summary](summary.csv) · [Design](design.json)
