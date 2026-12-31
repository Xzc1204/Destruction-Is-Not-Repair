# Destruction Is Not Repair

**Stage-Wise Component Interventions in Continual DreamerV3**

Zicheng Xu · Yifan Zhang

Accepted for publication in **Findings of AAMAS 2027**

[Paper · author preprint](paper/preprint.pdf) · [Code](src/interventions) · [Results](paper/tables.json) · [Reproduction guide](docs/reproduce.md) · [BibTeX](paper/citation.bib) · [MIT license](LICENSE)

[![Reproduction checks](https://github.com/Xzc1204/Destruction-Is-Not-Repair/actions/workflows/tests.yml/badge.svg)](https://github.com/Xzc1204/Destruction-Is-Not-Repair/actions/workflows/tests.yml)

When an agent forgets how to play Pong, which weights should we restore? Swapping the adapted policy into the original agent erased most of its score. Putting the old policy back into the adapted agent recovered **less than 1%** of the lost score in the four late checkpoints we tested. The same weights had different effects depending on the rest of the agent.

![Figure 1. A Pong agent learns a second game. Recombining the original and adapted weights gives eight agents at each checkpoint.](paper/overview.png)

## Quick start

Use Python 3.11 or 3.12 in a fresh virtual environment. The following checks run on CPU without game files or model weights.

```bash
git clone https://github.com/Xzc1204/Destruction-Is-Not-Repair.git
cd Destruction-Is-Not-Repair
python -m pip install -r requirements.txt
python scripts/demo.py
python scripts/verify_paper.py
python scripts/verify_replication.py
python -m unittest discover -s tests -v
```

The demo swaps **synthetic** parameter arrays. The two verifiers read **recorded** scores. The first checks Tables 1–3 and resamples evaluation seeds 10,000 times. The second checks the time course, controls, independent source and Table 4.

## Which weights restore performance?

The first six transfers start from one Pong agent. After eight learner updates, restoring its recurrent dynamics alone recovered **97.8–99.8%** of the lost Pong return. At the late checkpoint no single restoration recovered more than 6%.

| Late checkpoint · Table 3 | R alone | H alone | R and H together |
| --- | ---: | ---: | ---: |
| Breakout 1 | 5.7% | 0.2% | **33.8%** |
| Breakout 2 | −0.2% | 0.2% | **63.1%** |
| Breakout 3 | 4.2% | 0.5% | **42.5%** |
| Boxing 1 | −0.2% | 0.2% | **83.8%** |
| Boxing 2 | 0.0% | 0.2% | **69.2%** |
| Boxing 3 | 0.6% | 0.2% | **98.6%** |

Percentages use the gap between the original and adapted agents. Negative values indicate a further loss. The late checkpoint is update 19,872 for Breakout 1 and 20,000 for the other runs.

![Figure 2. Pong returns for each weight combination, early and late, after transfer to Breakout or Boxing.](paper/results.png)

Across the three Breakout runs, adding H to R recovered another **43.31 percentage points** on average. The two-level 95% bootstrap interval was [26.88, 62.73]. The run-only *t* interval [−2.05, 88.66] includes zero. With three runs from one source, the mean effect across training runs remains uncertain. Boxing runs 2 and 3 have means only.

A second, independently trained Pong agent recovered **20.87%** with joint restoration in one Breakout transfer. Recovery also came at a cost on the new game.

| Paired late evaluation · [Table 4](paper/replication.json) | Change in Pong | Change in Breakout |
| --- | ---: | ---: |
| Original source · Breakout 2 | +23.97 | −21.10 |
| Independent source | +7.97 | −15.17 |

These are raw score changes from a separate evaluation with matched action counters. [Evaluation details](docs/replication.md) explain why they differ from subtracting the means in Table 1.

## Reading the eight interventions

Each bit picks the source of a group of weights. **0** selects the original Pong checkpoint and **1** selects the adapted checkpoint. E is the encoder, R the recurrent dynamics and H the prediction and control heads. A single configuration answers two questions.

| E R H | Insert into the original agent | Restore in the adapted agent |
| :---: | --- | --- |
| `000` | None | E + R + H |
| `001` | H | E + R |
| `010` | R | E + H |
| `011` | R + H | E |
| `100` | E | **R + H** |
| `101` | E + H | **R** |
| `110` | E + R | H |
| `111` | E + R + H | None |

For example, compare `010` with `000` to measure damage from adapted dynamics. Compare `101` with `111` to measure repair by old dynamics. Compare `100` with `101` to isolate the additional benefit of restoring the heads. [The metric code](src/interventions/metrics.py) checks the exact relationship between these contrasts and pairwise interactions.

## Reproducing the paper

```bash
python scripts/reproduce_tables.py --output outputs/tables.json
python scripts/plot_results.py
```

The table script writes full-precision estimates and intervals to a new file. The plot script redraws Figures 2 and 3 from rounded means. [Figure 3](paper/template.png) shows how the Pong score floor affects the interpretation of large interactions.

| Question | Evidence and code |
| --- | --- |
| How do we reconstruct the paper tables? | [Data map](docs/reproduce.md) · [Paired inference](docs/statistics.md) |
| How do we isolate the policy inside H? | [Parameter groups](src/interventions/components.py) · [Swaps](src/interventions/intervention.py) |
| What happens between updates 8 and 20,000? | [Five checkpoints and controls](docs/replication.md) |
| How do we evaluate new agents? | [Training and panel protocol](docs/protocol.md) · [Configuration](configs/atari.json) |

## Training and evaluation

Preview the three stages on CPU. These commands print plans without launching training.

```bash
python scripts/train.py --run runs/pong --seed 1 --plan
python scripts/adapt.py --run runs/breakout --source runs/pong/U53127 --seed 1 --game breakout --plan
python scripts/evaluate.py --run runs/late --source runs/pong/U53127 --adapted runs/breakout/U20000 --game pong --arms cube --counters source --plan
```

For actual runs, follow the [separate Linux and CUDA installation](docs/protocol.md#optional-model-environment). The model runner reconstructs the protocol against a pinned public DreamerV3 revision. Full GPU training and Atari rollouts have not been validated for this release. The archive omits ROMs, trained weights and replay buffers.

## Citation

```bibtex
@inproceedings{xu2027destruction,
  title     = {Destruction Is Not Repair: Stage-Wise Component Interventions in Continual {DreamerV3}},
  author    = {Xu, Zicheng and Zhang, Yifan},
  booktitle = {Findings of AAMAS 2027},
  year      = {2027},
  note      = {Accepted for publication}
}
```

## License and acknowledgments

The research software is available under the [MIT License](LICENSE). See [NOTICE.md](NOTICE.md) for paper, figure, data and upstream rights. We thank the authors and maintainers of [DreamerV3](https://github.com/danijar/dreamerv3) and the [Arcade Learning Environment](https://github.com/Farama-Foundation/Arcade-Learning-Environment).
