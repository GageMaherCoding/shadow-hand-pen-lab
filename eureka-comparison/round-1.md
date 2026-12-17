# Eureka reward reflection

Round winner is `eureka-shadow-axis-and-hold`. Retained best is `eureka-shadow-axis-and-hold`.

Candidates are ranked by most held targets, then fewest drops, then lowest mean final error.

| Candidate | Targets held | Drops | Mean final error |
| --- | ---: | ---: | ---: |
| `eureka-shadow-axis-and-hold` | 5/16 | 0 | 6.929° |
| `eureka-shadow-native-and-progress` | 3/16 | 0 | 7.777° |

### Feedback for `eureka-shadow-axis-and-hold`

```json
{
  "axis_error": 2.0,
  "held_alignment": 0.22,
  "drop": 1.5
}
```

Selection trials by target angle.

| Target angle | Targets held | Mean final error |
| ---: | ---: | ---: |
| 8° | 4/8 | 5.497° |
| 12° | 1/8 | 8.360° |

Checkpoint metric samples with maximum, mean, and minimum over the full trace.

- `held_target` [0.00, 0.00, 1.00, 2.00, 2.00, 3.00, 3.00, 3.00, 3.00, 4.00, 4.00]. Maximum 4.00, mean 2.27, minimum 0.00.
- `drops` [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00]. Maximum 0.00, mean 0.00, minimum 0.00.
- `mean_final_error_deg` [10.16, 9.31, 8.28, 8.06, 7.74, 7.45, 7.54, 7.28, 6.64, 6.46, 6.31]. Maximum 10.16, mean 7.75, minimum 6.31.
- `reward_axis_error` [-0.3602, -0.3310, -0.3107, -0.3112, -0.2712, -0.2831, -0.2906, -0.2711, -0.2662, -0.2727]. Maximum -0.2662, mean -0.2968, minimum -0.3602.
- `reward_held_alignment` [0.0437, 0.0538, 0.0623, 0.0630, 0.0846, 0.0769, 0.0772, 0.0824, 0.0861, 0.0840]. Maximum 0.0861, mean 0.0714, minimum 0.0437.
- `reward_drop` [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, -0.0010, -0.0012]. Maximum 0.0000, mean -0.0002, minimum -0.0012.

Use the task results and individual reward terms to propose a revised recipe.

[Eureka metric summaries](https://github.com/eureka-research/Eureka/blob/9eee42808b52d8abc14845d1547bfde886403ccc/eureka/eureka.py#L237-L267) · [Eureka winner selection](https://github.com/eureka-research/Eureka/blob/9eee42808b52d8abc14845d1547bfde886403ccc/eureka/eureka.py#L288-L300)
