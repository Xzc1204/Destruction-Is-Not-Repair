# Destruction Is Not Repair: Stage-Wise Component Interventions in Continual DreamerV3

**Zicheng Xu · Yifan Zhang**

Accepted for publication in **Findings of AAMAS 2027**

[Paper (preprint)](paper/preprint.pdf) · [Code](src/interventions) · [Training and evaluation](docs/protocol.md) · [Reproduction](docs/reproduce.md) · [BibTeX](paper/citation.bib) · [License](LICENSE)

![Eight combinations of original and adapted DreamerV3 components at early and late checkpoints](paper/overview.png)

## Quick start

Run the synthetic demo and check the paper tables on CPU with Python 3.11 or 3.12.

```bash
git clone https://github.com/Xzc1204/Destruction-Is-Not-Repair.git
cd Destruction-Is-Not-Repair
python -m pip install -r requirements.txt
python scripts/demo.py
python scripts/verify_paper.py
python scripts/verify_replication.py
```
