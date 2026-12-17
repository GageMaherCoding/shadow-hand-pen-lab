# Eureka reward reflection

Round winner is `eureka-shadow-refined`. Retained best is `eureka-shadow-refined`.

Candidates are ranked by most held targets, then fewest drops, then lowest mean final error.

| Candidate | Targets held | Drops | Mean final error |
| --- | ---: | ---: | ---: |
| `eureka-shadow-refined` | 6/16 | 0 | 6.847° |
| `eureka-shadow-axis-and-hold` | 5/16 | 0 | 6.929° |

### Feedback for `eureka-shadow-refined`

```json
{
  "axis_error": 2.0,
  "axis_progress": 3.0,
  "held_alignment": 0.22,
  "drop": 1.5
}
```

Selection trials by target angle.

| Target angle | Targets held | Mean final error |
| ---: | ---: | ---: |
| 8° | 4/8 | 5.290° |
| 12° | 2/8 | 8.403° |

Checkpoint metric samples with maximum, mean, and minimum over the full trace.

- `held_target` [0.00, 0.00, 1.00, 1.00, 2.00, 3.00, 3.00, 3.00, 4.00, 3.00, 4.00]. Maximum 4.00, mean 2.18, minimum 0.00.
- `drops` [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00]. Maximum 0.00, mean 0.00, minimum 0.00.
- `mean_final_error_deg` [10.16, 9.37, 8.21, 8.08, 7.76, 7.43, 7.32, 7.20, 7.16, 7.09, 6.56]. Maximum 10.16, mean 7.85, minimum 6.56.
- `reward_axis_error` [-0.3601, -0.3336, -0.3114, -0.3108, -0.2718, -0.2830, -0.2940, -0.2722, -0.2651, -0.2683]. Maximum -0.2651, mean -0.2970, minimum -0.3601.
- `reward_axis_progress` [-0.0006, -0.0001, 0.0003, 0.0003, 0.0006, 0.0004, 0.0002, 0.0003, 0.0004, 0.0007]. Maximum 0.0007, mean 0.0002, minimum -0.0006.
- `reward_held_alignment` [0.0436, 0.0529, 0.0621, 0.0639, 0.0854, 0.0781, 0.0771, 0.0833, 0.0892, 0.0874]. Maximum 0.0892, mean 0.0723, minimum 0.0436.
- `reward_drop` [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, -0.0012, -0.0018]. Maximum 0.0000, mean -0.0003, minimum -0.0018.

Use the task results and individual reward terms to propose a revised recipe.

[Eureka metric summaries](https://github.com/eureka-research/Eureka/blob/9eee42808b52d8abc14845d1547bfde886403ccc/eureka/eureka.py#L237-L267) · [Eureka winner selection](https://github.com/eureka-research/Eureka/blob/9eee42808b52d8abc14845d1547bfde886403ccc/eureka/eureka.py#L288-L300)
