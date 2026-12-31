# Reproducing the factorial analysis

Run the following from the repository root after installation. The first command checks the manuscript. The second writes all estimates and intervals to a new file. Choose a fresh path for each run.

```sh
python scripts/verify_paper.py
python scripts/reproduce_tables.py --output outputs/factorial.json
```

For a quick smoke test, pass `--draws 200` to the second command. Use the default 10,000 draws for comparison with the paper. Neither command loads a checkpoint.

## How to read the evidence

[The table transcription](../paper/tables.json) contains the displayed values for Tables 1–3 in the accepted manuscript. B1–B3 denote the three Breakout transfers. X1–X3 denote the Boxing transfers. In Table 2, triples are ordered as estimate, lower bound and upper bound. Scalars are estimates only. All six transfers share one Pong agent.

| Quantity | Source | Check |
| --- | --- | --- |
| Table 1 | [Pong episodes](../data/main/episodes.csv) for B1–B3 and X1 | Average 30 episodes per arm. Check 64 scores at one decimal for Breakout and two for Boxing. X2–X3 contribute a further 32 published means. |
| Table 2 | Full-precision means for B1–B3 and X1, rounded means for X2–X3 | Compare seven late factorial effects per run, including 28 paired 95% intervals. |
| Table 3 | Rounded Table 1 scores | Recompute all 54 recovery, interaction and template entries. |
| Section 5.4 | Three Breakout runs | Recompute the mean gain, two-level bootstrap and run-only interval. |
| Boxing target check | [90 Boxing episodes](../data/main/boxing_target.csv) | X1 scores average −11.27, −18.60 and 91.43 at 0, 8 and 20,000 updates. Additional runs would be needed to audit the cross-run SD. |

The 2,040 Pong scores span four runs and 17 groups of 30 episodes each. Every run has one shared baseline (`PRE_000`), seven early and seven late swaps, and two native evaluation controls. We retain the native controls as separate records. Arm 111 comes from each cube's own evaluation. The late B1 checkpoint has 19,872 learner updates even though the native export labels the late budget `U20000`. All other main late checkpoints have 20,000 updates.

The original evaluator recorded episode positions. We recovered the seed for each position from the common evaluation schedule, generated with `np.random.default_rng(20260919).integers(1, 2**31, 30)`. The loader checks that all groups have the same 30 distinct seeds in the same positions. The Boxing target file retains the original positions only.

## A worked example

In late B1, arm 100 uses the adapted encoder with the old dynamics and heads. Its mean Pong score is −6.9, compared with −20.6 for the adapted agent and 19.9 for the original agent. Restoring dynamics and heads recovers 100 × (−6.9 + 20.6) / (19.9 + 20.6) = 33.83% of the gap.

```python
import json
from pathlib import Path
from interventions.metrics import effects

tables = json.loads(Path("paper/tables.json").read_text(encoding="utf-8"))
row = effects(tables["table1"]["B1"]["late"])
print(round(row["Q_RH"], 1))  # 33.8
```

The [metric implementation](../src/interventions/metrics.py) orders the bits as E, R, H. A **1** selects adapted weights. Each factorial contrast uses the product of the chosen signs (+1 for adapted, −1 for old), summed against the eight arm means and scaled by 25/G. The code checks the pairwise identity, endpoint decomposition and conjunction residual on every draw. A small positive G can inflate a ratio. Inspect the raw scores first. The calculator rejects zero and negative gaps.

Rounding matters. For instance, the largest absolute early asymmetry is 2.69 percentage points in the rounded Table 1 calculation and 2.86 with episode precision (B2, encoder). The upper end of early Breakout recovery with R alone is 98.8% with rounded scores and 98.9% with episode precision. Keep the two output sections `from_rounded_means` and `from_episodes` separate.

## Uncertainty and sensitivity

[Statistics code](../src/interventions/statistics.py) uses NumPy default generators and percentile intervals without multiplicity adjustment. Each within-run stream visits B1, B2, B3 and X1 in order, early then late.

| Analysis | RNG seed | Resampling unit |
| --- | ---: | --- |
| Table 2 | 20261121 | One 30-position panel shared by eight arms. Recompute G on every draw. |
| Independent-arm comparator | 20261123 | A separate panel for each arm. |
| Denominator sensitivity | 20261122 | Reuse the same paired draw for fixed and resampled G. The largest endpoint shift for the R+H gain over R is 0.44 points. |
| Breakout two-level interval | 20261122 | Start a separate stream. Resample three runs, then draw one shared panel across runs and arms. Normalize within each run before averaging. |

The late gains over R alone are 28.11, 63.56 and 38.25 percentage points. The mean is 43.31. The two-level bootstrap gives [26.88, 62.73]. A Student t interval with two degrees of freedom gives [−2.05, 88.66]. The latter spans zero. Replaying more episodes sharpens estimates at fixed checkpoints while the number of independent training runs stays at three. The independent source transfer belongs to a separate analysis.

## Auxiliary policy split

The paper reports 86.8–99.5% damage from inserting the adapted policy and less than 1% recovery from restoring that policy alone across B1–B3 and X1. Restoring the policy with R added 28.1–84.0 percentage points over restoring R alone. These are manuscript summaries. The original four paired P/N panels are absent from this archive.

For a newly evaluated split, pass `interventions.statistics.policy_split` a mapping from `000`, `111`, `101`, `insert_P`, `insert_N`, `restore_P`, `restore_N`, and `restore_RP` to arrays of scores in the same seed order. The helper resamples those columns jointly. A synthetic shared-noise test exercises this calculation.
