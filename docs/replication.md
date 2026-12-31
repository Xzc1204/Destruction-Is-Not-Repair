# Additional Breakout experiments

Run these checks from the repository root with Python and the standard library.

```bash
python scripts/verify_replication.py
python scripts/verify_replication.py --json
```

The first command checks the archived scores against [reference results](../paper/replication.json). The second prints the same recomputed values as JSON. Both check evaluation records without training an agent. Each treatment has **one training run**. Intervals below describe variation over evaluation episodes at the saved checkpoints.

## Score file

[The CSV](../data/replication/scores.csv) contains 110 panels of 30 episodes each. We extracted scores from evaluation outputs, checked every vector against its summary and joined the corresponding ordered seed list for each game. One panel comes directly from [the main score file](../data/main/episodes.csv). The verifier checks this overlap. Counting both files together would count those 30 scores twice.

| Field | Interpretation |
| --- | --- |
| `branch` | Training trajectory or control, as listed below |
| `updates` | Learner updates since training resumed |
| `game` | Evaluation game, either Pong or Breakout |
| `arm` | Three digits in E/R/H order (0 old, 1 adapted), or `RP` for old dynamics and policy with adapted encoder and other heads |
| `episode_index`, `episode_seed` | Position from 0 through 29 and environment seed for the game-specific panel |
| `score` | Unnormalized episode return |

The verifier requires the full observed panel inventory, checks each seed against the corresponding position within its game and verifies the SHA-256 digest of the UTF-8 file with LF line endings. The intervention arms `RP` and `100` gave identical scores episode by episode wherever both were measured. This checks the acting path. The remaining heads still participate in learning.

## Section 5.5 — eight updates and the time course

| Branch | What changed | Pong | Breakout |
| --- | --- | ---: | ---: |
| `pong_carry` | Continue Pong, keep optimizer | 19.53 | — |
| `pong_reset` | Continue Pong, reset optimizer | 19.80 | — |
| `timeline` at 8 | Switch to Breakout, keep optimizer | −21.00 | 1.37 |
| `breakout_carry` | Switch, fixed training seed, keep optimizer | −21.00 | 0.00 |
| `breakout_reset` | Switch, fixed training seed, reset optimizer | 19.87 | 1.70 |

All five rows use empty replay. The first three branches share an action counter of 106,523 at eight updates. The Atari training seed was unset for these branches. The final two rows share an Atari training seed. The reset restarted a 1,000-update learning-rate warmup, so the comparison includes both changes. Dashes indicate unmeasured scores.

The `timeline` branch follows one new transfer from the original source. Each checkpoint includes all eight Pong arms. The Breakout panel contains the adapted agent and the R, H, R+H and R+P restorations. Pong scores after restoring R alone dropped from 19.00 to −20.50 between updates 8 and 64. The adapted heads still achieved 17.20 with the original encoder and dynamics at update 2,000.

## Section 5.5 — independent source

For `second`, a separate Pong training run completed 53,127 learner updates over 1,702,080 environment transitions. The subsequent Breakout transfer ran for 20,000 learner updates. Both checkpoints have full Pong panels. On Breakout, the early evaluation covers only the adapted agent. The late evaluation also covers the four restorations above.

| Contrast on Pong | Estimate | Paired 95% interval |
| --- | ---: | ---: |
| At 8, R alone minus adapted (`101 − 111`) | +38.70 points | [37.90, 39.43] |
| At 20,000, R+H minus R (`100 − 101`) | +8.27 points | [6.83, 9.73] |
| At 20,000, joint recovery as a fraction of the gap | 20.87% | [16.97, 24.96]% |

Each interval uses 10,000 paired bootstrap draws of 30 episode indices with replacement. The early analysis used Python's `Random(20261122).choices` and linearly interpolated percentiles. The late analysis used `Random(20261124).randrange` per index and the 250th and 9,750th sorted draws. We recompute the denominator for each late recovery draw and check that it stays positive. The denominator uses `000 − 111` with the same action counters as the restored agent.

## Table 4 — the cost of joint restoration

We compute the mean of 30 within-game score differences, `100 − 111`, before rounding. On each game the hybrid uses the adapted checkpoint's action counters. These counters affect evaluation randomness. The original Pong baseline is the native agent in Breakout Run 2 (`seed1`, `NATIVE_U20000_PONG`). The original factorial panel used source counters for the recombinations. Subtracting Table 1 means therefore answers a different question.

| Transfer | Pong change | Breakout change |
| --- | ---: | ---: |
| `original` (Breakout Run 2) | +23.97 | −21.10 |
| `second` (independent Pong source) | +7.97 | −15.17 |

These are separate game scores. A point in one game has a different scale from a point in the other. The `timeline` trajectory is separate from both transfers in Table 4.
