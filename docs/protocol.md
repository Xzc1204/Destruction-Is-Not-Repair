# From a Pong checkpoint to a paired intervention panel

## Scope

The model path is a reconstruction against [public DreamerV3](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c).
The historical training environment used a modified runner with deterministic
budget controls. The original source weights, replay, complete historical fork
and per-run execution states are outside this release. The training and
evaluation paths below need independent validation on a CUDA host. Use the
archived measurements to check published values. New runs measure variation.

### Which experiment does each run describe?

| Target | Run | Adaptation seed | Late relative update | Optimizer at switch |
| --- | --- | --- | ---: | --- |
| Breakout | 1 | 0 | 19,872 | Carryover requested |
| Breakout | 2 | 1 | 20,000 | Carryover verified from step counters |
| Breakout | 3 | 2 | 20,000 | Carryover requested |
| Boxing | 1 | 3 | 20,000 | Carryover verified from loaded keys |
| Boxing | 2–3 | Unknown | 20,000 | Unknown. Only arm means retained |

All main runs use the original Pong source and empty replay at transfer.
Breakout Run 1 includes a resume. The archived relative origin for that run
has learner counter 53,255, compared with 53,127 for runs 2 and 3. The late
counter is 73,127. A fresh uninterrupted rerun to 19,872 matches the relative
budget only. Report a new run under its own identifier.

## Optional model environment

Use Linux with Python 3.11, a CUDA 12 compatible NVIDIA driver, a GPU with
room for the full 8,192-unit model and sufficient host memory for Atari replay.
One archived agent file is about 2.3 GB. Each additional snapshot costs a
similar amount. The independent training run used a 60 GiB free-space check.
The model path keeps agent-only snapshots. It does not save a resumable replay
buffer. Allocate additional memory for the live replay and checkpoint copies.
Hardware requirements depend on the JAX runtime and device.

Start in the release root. Place an authorized copy of each Atari ROM in
the directory named by `ALE_ROM_PATH` as `pong.bin`, `breakout.bin` and
`boxing.bin`. The package neither acquires ROMs nor accepts licenses.

```bash
python3.11 -m venv .venv-model
source .venv-model/bin/activate
python -m pip install -r requirements-model.txt
python -m pip install --no-deps -e .
git clone https://github.com/danijar/dreamerv3.git ../dreamerv3
git -C ../dreamerv3 checkout --detach e01491fad6434b2245a3b8ca201dd7faedcc458c
export PYTHONPATH="$(cd ../dreamerv3 && pwd)"
export ALE_ROM_PATH="$HOME/atari-roms"
python -c "import jax; print(jax.devices())"
```

The selected upstream revision provides the Atari implementation against
which this runner was written. The launcher checks eight source hashes before
constructing the agent. The pinned packages are a reconstruction environment,
not a recovered historical lockfile. The CPU quick start uses its own environment.

## Train and adapt

All commands support `--plan` from the CPU installation. It checks the
protocol and prints the intended schedule without reading models or launching
training. Remove that flag only in the model environment. Use new output
directories and trusted local checkpoints. Elements loads Python pickle files.

```bash
python scripts/train.py --run runs/pong --seed 1 --plan
python scripts/evaluate.py --source runs/pong/U53127 --adapted runs/pong/U53127 \
  --game pong --arms source --counters source --run runs/source-check --plan
python scripts/adapt.py --source runs/pong/U53127 --game breakout --seed 1 \
  --updates 8 64 512 2000 20000 --run runs/breakout --plan
python scripts/adapt.py --source runs/pong/U53127 --game boxing --seed 3 \
  --run runs/boxing --plan
```

Seed 1 trains a new Pong agent from scratch following the independent-source
budget. Its historical quality criterion was a positive mean over the 30 Pong
episodes. Check the mean in `source-check/000.csv` before adaptation. The
paper's second source had one Breakout transfer. Boxing from this new source
is an extension. To study the primary design, train a separate source with
seed 0 and use the recorded adaptation seeds above.

We use 16 environments, batches of 16 sequences of length 64, replay context
1 and training ratio 32. The first update follows 2,048 environment transitions.
Each subsequent update follows 32 more. Update 8 therefore corresponds to
2,272 transitions and update 20,000 to 642,016. These are calls to the
environment, including reset transitions, rather than raw ALE frames. The
Atari wrapper repeats an action up to four times. Training environments use
their default random initialization. For the matched optimizer comparison,
run two separate transfers with `--updates 8 --fixed-env-seeds` and select
`--optimizer carry` or `--optimizer reset`. Reset excludes `opt/` and restarts
the 1,000-update learning-rate warmup. To run the same-task control, set
`--game pong --updates 8` without `--fixed-env-seeds`.

## Evaluate the eight combinations

```bash
for step in U008 U20000; do
  python scripts/evaluate.py --source runs/pong/U53127 --adapted runs/breakout/$step \
    --game pong --arms cube --counters source --run runs/cube-$step --plan
done
python scripts/evaluate.py --source runs/pong/U53127 --adapted runs/breakout/U20000 \
  --game pong --arms split --counters source --run runs/split --plan
for game in pong breakout; do
  python scripts/evaluate.py --source runs/pong/U53127 --adapted runs/breakout/U20000 \
    --game "$game" --arms cost --counters adapted --run runs/cost-$game --plan
done
```

Each arm produces a CSV of raw returns keyed by episode seed. The eight codes
use the order E, R, H. Zero selects Pong weights and one selects adapted weights.
A new agent payload combines 12 encoder leaves, 27 dynamics leaves and 65
head leaves. The policy P accounts for 11 of the 65. The other 54 form N.
The 184 optimizer leaves stay with the adapted payload and play no role in
action selection. The split includes inserting and restoring P and N separately.
Restoring R and P leaves E and N adapted. See
[component ownership](../src/interventions/components.py) for exact prefixes.

The two evaluation protocols use different action counters. Select the source
for the original factorial design and the adapted agent for the paired
two-game cost experiment. Raw differences between these protocols can vary
because counter state affects categorical action sampling. The cost experiment
compares arm 100 with 111 using the same counter source on each game.

Each arm runs sequentially with policy seed 0 and a fresh driver initialized
through Dreamer's policy initializer. Each episode constructs ALE with its
panel seed **before** loading the ROM. A separate NumPy generator uses that
seed for 0–30 random no-ops. The implementation preserves the archived
reset-time frame copy, including its direction. ALE uses sticky actions
with probability 0.25, two-frame max pooling, 96 × 96 grayscale observations,
18 action indices and a 108,000-frame limit. The panel resets the environment
for each episode while the agent's action counter advances across episodes.
Pong and Breakout have distinct 30-seed panels in
[atari.json](../configs/atari.json). Boxing is available as an adaptation
target with Pong evaluation. The public panel runner omits Boxing scoring
because the complete historical target panel is unavailable.
