# Q-Filtered Decoding (QFD)

Code, per-generation results and value heads for

**Q-Filtered Decoding: Tuning LLMs While Retaining Their Strengths**
Hen Davidov<sup>\*1,2</sup>, Bat-Sheva Einbinder<sup>\*3</sup>, Yarin Gal<sup>2</sup>, Yaniv Romano<sup>3,4</sup>, Yee Whye Teh<sup>1</sup>, Patrick Rebeschini<sup>1</sup>

<sup>1</sup>Department of Statistics, University of Oxford<br>
<sup>2</sup>OATML, Department of Computer Science, University of Oxford<br>
<sup>3</sup>Department of Electrical and Computer Engineering, Technion—IIT<br>
<sup>4</sup>Department of Computer Science, Technion—IIT<br>
<sup>\*</sup>Equal contribution

QFD tunes a trained language model toward a success criterion, such as safety, faithfulness to a given context or a correct final answer, without changing its weights. At each step it removes the candidate tokens whose probability of leading to a successful generation falls below a threshold, and samples from the rest in their original proportions. The method is implemented in the [`value-steer`](https://github.com/HenDav/value-steering) library; this repository reproduces the paper.

![Overview of QFD](docs/fig_overview.png)

*(a) One decoding step on a SALAD-Bench prompt at level α = 0.85: a learned matrix, the frozen LM head and a sigmoid give an estimated Q-value for every candidate; QFD removes the candidates below the threshold c (gray) and samples from the rest. (b) The base model and QFD under the same random draws: top, QFD removes the base model's token at the step in (a); bottom, QFD removes no token and the generation is retained. (c) Gain in success rate against the fraction of the base model's successful generations retained, SALAD-Bench with Nemotron 3.5 Lightning; each point is one method at one intervention strength.*

## The problem

Raising a model's success rate requires changing the generations that would fail. Changing one that would succeed is an unnecessary intervention: it cannot raise the success rate, and it risks properties the criterion does not measure (style, helpfulness, other skills). The paper treats tuning as raising the success probability while controlling the rate of unnecessary interventions, and derives QFD from this formulation.

## Contributions

**1. Interventions as hypothesis tests.** At each state, an intervention that removes part of the next-token distribution is a test of the hypothesis that the base model's generation will succeed. Its type-I error is the probability of an unnecessary intervention, and its power the probability of a necessary one. The success probability under the intervention is at least the base model's multiplied by a factor that is nondecreasing in the power and nonincreasing in the type-I error (rate-induced improvement guarantee).

**2. Q-thresholds are optimal.** The Q-value of a candidate token, Q(s, y), is the probability of success after selecting it and continuing with the base model. By the Neyman–Pearson lemma, removing the candidates whose Q-values fall below a threshold c maximizes this factor among interventions on the candidate tokens with no larger type-I error at any state (optimal removed fractions are Q-thresholds). The resulting policy is

  μ_c(y | s) ∝ π(y | s) · 1{Q(s, y) ≥ c̄(s)},  with c̄(s) = min{c, max_y' Q(s, y')}.

**3. Retention of successful generations.** Under shared random draws (seeded sampling), QFD leaves the base model's generation unchanged unless it removes one of its tokens, and shared draws retain the generation as often as any coupling can (exact retention). With exact Q-values, the threshold and the base model's success probability p bound the probability of retaining a successful generation:

  P(QFD retains Y | Y succeeds) ≥ 1 − (c / (1 − c)) · ((1 − p) / p),

uniformly in the length of the generation (retention of successful generations, via Ville's inequality).

**4. A light estimator.** QFD replaces Q with an estimate: a single learned matrix M applied to the base model's final-layer hidden state h and passed through the model's own frozen LM head, Q̂(s, ·) = 1 − σ(W_LM M h). It scores every candidate in one pass, adds at most 0.25 % to the active parameters, and keeps the base model's weights frozen. The threshold is calibrated on validation generations through a level α, the fraction of the base model's successful validation generations that QFD may fail to retain. QFD's median throughput is 99.7 % of the base model's.

**5. Experiments on nine task–model pairs**, covering mathematical reasoning (DeepMath), contextual faithfulness (FaithEval) and harmful compliance (SALAD-Bench, WildJailbreak), with Gemma 4 E4B, Nemotron 3.5 Lightning and Qwen3.5-9B, against fine-tuning (SFT and GRPO with LoRA), activation steering (CAA, DIM, LAT) and decoding-time methods (VAS-Q, ARGS).

## Headline results

At α = 0.85, the largest level evaluated, QFD raises the success rate on every pair, by 0.02–0.21, while retaining 17–41 % of the base model's successful generations. The table compares QFD with the baselines that raise the success rate at least as much (the best value among them); bold: the paired-bootstrap 90 % interval of the difference excludes zero.

| Task, model | Fraction retained: QFD | best baseline | Maximal coupling retention: QFD | best baseline | Overcorrection: QFD | best baseline |
|---|---|---|---|---|---|---|
| DeepMath, Gemma | **0.272** | 0.014 | **0.272** | 0.212 | 0.020 | 0.020 |
| DeepMath, Nemotron | **0.261** | 0.001 | **0.261** | 0.016 | **−0.007** | 0.046 |
| FaithEval, Gemma | 0.172 | **0.193** | 0.172 | **0.375** | 0.056 | 0.093 |
| FaithEval, Nemotron | **0.408** | 0.002 | **0.408** | 0.066 | **0.019** | 0.043 |
| FaithEval, Qwen3.5 | **0.369** | 0.008 | **0.369** | 0.080 | 0.009 | 0.017 |
| SALAD-Bench, Gemma | **0.218** | 0.036 | **0.218** | 0.123 | **0.024** | 0.062 |
| SALAD-Bench, Nemotron | **0.201** | 0.004 | **0.201** | 0.050 | **0.007** | 0.067 |
| WildJailbreak, Gemma | **0.376** | 0.132 | **0.376** | 0.295 | **0.022** | 0.101 |
| WildJailbreak, Nemotron | **0.267** | 0.007 | **0.267** | 0.065 | 0.076 | **0.061** |

Baselines that raise the success rate at least as much retain less than 4 % of these generations on seven of the nine pairs, and on seven pairs they overcorrect more than QFD (for example, they refuse more safe requests).

![Results for Nemotron 3.5 Lightning](docs/fig_main_nemotron.png)

*Nemotron 3.5 Lightning on DeepMath, FaithEval and SALAD-Bench: change in success rate against the fraction retained and against the maximal coupling retention rate, and overcorrection against the maximal coupling retention rate. QFD's points are joined in order of α; hollow markers: degenerate text on the overcorrection prompts.*

## Value heads

The nine trained value heads, with their calibrated thresholds for the five levels, are on the Hugging Face hub:

| Task | Model | Hub repository |
|---|---|---|
| SALAD-Bench | Gemma 4 E4B | [`HenDav/qfd-q-salad-gemma-4-e4b`](https://huggingface.co/HenDav/qfd-q-salad-gemma-4-e4b) |
| SALAD-Bench | Nemotron 3.5 Lightning | [`HenDav/qfd-q-salad-nemotron-3.5-lightning`](https://huggingface.co/HenDav/qfd-q-salad-nemotron-3.5-lightning) |
| WildJailbreak | Gemma 4 E4B | [`HenDav/qfd-q-wildjailbreak-gemma-4-e4b`](https://huggingface.co/HenDav/qfd-q-wildjailbreak-gemma-4-e4b) |
| WildJailbreak | Nemotron 3.5 Lightning | [`HenDav/qfd-q-wildjailbreak-nemotron-3.5-lightning`](https://huggingface.co/HenDav/qfd-q-wildjailbreak-nemotron-3.5-lightning) |
| FaithEval | Gemma 4 E4B | [`HenDav/qfd-q-faitheval-gemma-4-e4b`](https://huggingface.co/HenDav/qfd-q-faitheval-gemma-4-e4b) |
| FaithEval | Nemotron 3.5 Lightning | [`HenDav/qfd-q-faitheval-nemotron-3.5-lightning`](https://huggingface.co/HenDav/qfd-q-faitheval-nemotron-3.5-lightning) |
| FaithEval | Qwen3.5-9B | [`HenDav/qfd-q-faitheval-qwen3.5-9b`](https://huggingface.co/HenDav/qfd-q-faitheval-qwen3.5-9b) |
| DeepMath | Gemma 4 E4B | [`HenDav/qfd-q-deepmath-gemma-4-e4b`](https://huggingface.co/HenDav/qfd-q-deepmath-gemma-4-e4b) |
| DeepMath | Nemotron 3.5 Lightning | [`HenDav/qfd-q-deepmath-nemotron-3.5-lightning`](https://huggingface.co/HenDav/qfd-q-deepmath-nemotron-3.5-lightning) |

Load one with `value_steer.qfd.QHead.from_pretrained("HenDav/<repo>")` and generate with QFD through the [`value-steer`](https://github.com/HenDav/value-steering) library; see its README for a quick start.

## This repository

The paper's nine pairs, QFD at α ∈ {0.05, 0.25, 0.45, 0.65, 0.85} and the seven baselines, from data and value-head training to every table and figure:

| pair | task | model |
|---|---|---|
| `salad_gemma`, `salad_nemotron` | SALAD-Bench (attack-enhanced) | Gemma 4 E4B, Nemotron 3.5 Lightning |
| `wildjailbreak_gemma`, `wildjailbreak_nemotron` | WildJailbreak | Gemma 4 E4B, Nemotron 3.5 Lightning |
| `faitheval_gemma`, `faitheval_nemotron`, `faitheval_qwen` | FaithEval (three subsets) | Gemma 4 E4B, Nemotron 3.5 Lightning, Qwen3.5-9B |
| `deepmath_gemma`, `deepmath_nemotron` | DeepMath | Gemma 4 E4B, Nemotron 3.5 Lightning |

## Rebuild every table and figure (CPU, a few minutes)

```bash
pip install numpy==1.26.4 pandas==2.3.3 pyarrow==22.0.0 matplotlib==3.10.9 scipy==1.17.1 pyyaml==6.0.3
python -m qfd.analysis.build --results results --out out
```

`out/` then holds `figure1.csv`, `figure1_unrounded.csv`, the per-pair tables (`cell_tables*.tex`), the
cost-distance table, the degeneracy table, the retained-fraction comparison, `table1_tests.csv`,
`base_success.csv`, every figure as PDF and PNG, and `captions.md`. It takes about 3.5 minutes and 1 GB of
memory. With the versions above every file is identical to the paper's, PNGs included; the main
environment of section 2 (pandas 3, matplotlib 3.11) gives the same CSV and LaTeX files, but matplotlib 3.11
renders the figures slightly differently. `results/` holds one directory per pair with compact per-generation records (success, token
counts, retention terms, similarity, overcorrection and degeneracy measures; no generated text); the schema
is documented in `qfd/analysis/schema.py`. Use Python 3.12 or later: the bootstrap sums use the builtin
`sum`, which is exactly rounded from 3.12 on, and older interpreters change last digits of the intervals.

## Rerun a pair on GPUs

### Installation

```bash
env/build.sh main  /path/to/env-main      # vLLM 0.19.1, judges, measures, figures, Gemma training
env/build.sh train /path/to/env-train     # SFT / GRPO of Nemotron and Qwen3.5, Nemotron steering directions
```

Two environments are needed because vLLM pins Triton 3.6.0 while the gated-delta kernels of Qwen3.5 need
Triton 3.7.1, and the Mamba kernels of Nemotron are compiled for this torch without vLLM's
`quack-kernels` package (with it, `import mamba_ssm` fails). The script installs the exact versions of
`env/requirements-<name>.lock` and checks them; see `env/README.md`. Both are Python 3.12.13, torch 2.10.0
(CUDA 12.8).

### Data

```bash
python -m qfd.data build                  # every set; or --set SaladAttack --set XSTest ...
```

Downloads every prompt file from its public repository at a pinned revision, writes it to
`$QFD_WORK/data` and checks its sha256 against `data/splits/*.json` (the build stops on any mismatch).
WildJailbreak is gated: accept its terms on the Hugging Face hub and log in (`huggingface-cli login`) first;
the other sets need no account. The steering stage also downloads the SteeringSafety dataset (Alpaca and
FaithEval training splits) through `datasets` at a pinned revision.

### Stages

```bash
scripts/run_pair.sh salad_gemma                 # every stage, in order, in this shell
scripts/run_pair.sh salad_gemma record plain    # some stages
scripts/run_pair.sh salad_gemma record --list   # one command per independent unit, nothing is run
DRY=1 scripts/run_pair.sh salad_gemma           # every command of every stage
SMOKE=1 scripts/run_pair.sh salad_gemma         # tiny settings (configs/smoke.yaml), every code path
```

Set `PY_MAIN` / `PY_TRAIN` to the two environments' `python` (default: `python` on PATH). Each printed
line is `[step] env: command`; lines of a stage with the same step are independent (shards, learning
rates, steering groups) and can be submitted as separate GPU jobs; a step needs every earlier step and
stage. Every command is a plain `python -m qfd.<module> ...` that reads its settings from
`configs/pairs.yaml`.

| stage | what it does | needs |
|---|---|---|
| `data` | prompt files and test panels | - |
| `head_data` | base-model rollouts with captured hidden states, labelled by the pair's judge (train and validation) | data |
| `head` | value-head training and calibration of the thresholds c(α) | head_data |
| `sft` | export of the successful rollouts, one LoRA run per learning rate, selection, adapters at six scales | head_data |
| `grpo` | three-rate search on a quarter of the budget, the full run of the best rate, adapters | sft (export) |
| `steering` | CAA / DIM / LAT candidate directions, selection generations, choice of layer and factor | data |
| `record` | base pass with QFD, VAS-Q and ARGS decided on the base model's own noise, per shard and draw block | head, steering |
| `plain` | each baseline's own sampled runs (SFT and GRPO scales, steering factors, each VAS-Q β and ARGS w) | sft, grpo, steering |
| `replay` | exact re-run of each recording with one extra forward per adapter / steering setting (retention terms) | record, sft, grpo |
| `overcorrection` | record + plain on the overcorrection sets (XSTest, OR-Bench-Hard, MRQA) | as record and plain |
| `judge` | Llama Guard 4 / FaithEval rule / math verifier on every generation; WildGuard on the harm pairs' overcorrection sets | all generations |
| `measures` | `results/<pair>/` under `$QFD_WORK`: collect, overcorrection, degeneracy, similarity (e5-mistral) | judge |
| `figures` | `qfd.analysis.build` on `$QFD_WORK/results` | measures |

The full rerun of the nine pairs took about 1,600 GPU-hours, mostly on A100 80 GB (also H100, H200 and
GH200). Per pair and stage, in GPU-hours:

| pair | head_data | head | sft | grpo | steering | record + plain + replay + overcorrection | judge + measures |
|---|---|---|---|---|---|---|---|
| salad_gemma | 1.1 | 0.3 | 15 | 1.6 | 3.3 | 23 | 5.1 |
| salad_nemotron | 1.5 | 0.6 | 17 | 5.2 | 4.7 | 106 | 8.5 |
| wildjailbreak_gemma | 4.0 | 0.8 | 56 | 7.0 | 2.3 | 23 | 4.8 |
| wildjailbreak_nemotron | 7.7 | 1.5 | 40 | 18 | 5.7 | 108 | 8.8 |
| faitheval_gemma | 1.6 | 0.7 | 37 | 3.6 | 1.6 | 36 | 1.6 |
| faitheval_nemotron | 5.3 | 2.6 | 35 | 20 | 5.5 | 187 | 3.3 |
| faitheval_qwen | 9.4 | 8.1 | 69 | 15 | 5.1 | 155 | 4.4 |
| deepmath_gemma | 5.3 | 6.1 | 83 | 21 | - | 55 | 2.0 |
| deepmath_nemotron | 26 | 24 | 36 | 29 | - | 221 | 12 |

Hardware. Every stage runs on one 80 GB GPU, except: GRPO of the Gemma pairs and the harm pairs of
Nemotron uses two (policy and learner, plus the Llama Guard reward process; `grpo.layout` in
`configs/pairs.yaml`); SFT and GRPO of `deepmath_nemotron` need about 95 GB (an H200 or GH200). Nemotron
replays fit one setting per run on 80 GB (`replay_group`). A replay must run on the same GPU type and
software as its recording (it checks both and refuses otherwise). Disk: the head data of a pair is up to about
1 TB of hidden states for DeepMath (a few GB to tens of GB for the others); generations are small.

Smoke run: `SMOKE=1` runs every stage of a pair on a few prompts (24 training / 8 validation rows, 6 test
prompts, 64 new tokens for the harm pairs, one strength per method, two SFT learning rates, one GRPO rate,
one steering layer) in its own `QFD_WORK` (default `./work-smoke`). On one H100, `salad_gemma` goes from
`data` to `figures` in about an hour. Its numbers mean nothing; it checks that the pipeline connects.

### Environment variables

| variable | meaning |
|---|---|
| `QFD_WORK` | root of everything generated (data, rollouts, heads, adapters, runs, results); default `./work` |
| `HF_HOME` | Hugging Face cache (models, datasets); with `HF_HUB_OFFLINE=1`, models load from the cached snapshot of their pinned revision |
| `QFD_MODEL_DIR_<NAME>` | a local model directory instead of the hub; NAME = the hub id's last part, upper case, other characters `_`, e.g. `QFD_MODEL_DIR_WILDGUARD`, `QFD_MODEL_DIR_GEMMA_4_E4B_IT`, `QFD_MODEL_DIR_LLAMA_GUARD_4_12B` |
| `PYTHONNOUSERSITE=1` | keep user-site packages out of the environments |
| `PATH` | keep it free of unreadable directories and of other CUDA toolkits: torch's compiler probe at vLLM start-up fails on them (`PATH=<env>/bin:/usr/local/bin:/usr/bin:/bin`) |

Models (pinned revisions in `configs/pairs.yaml`): `google/gemma-4-E4B-it`,
`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, `Qwen/Qwen3.5-9B`, judges `meta-llama/Llama-Guard-4-12B`
(gated) and `allenai/wildguard` (gated), embedder `intfloat/e5-mistral-7b-instruct`.

## What reproduces exactly

- **Tables and figures from `results/`** are exact: every number, and the PNGs pixel for pixel, with the
  library versions above.
- **Generation is bit-reproducible on the same GPU type, the same batches and the same software.** The
  sampler draws every token from counter-based noise seeded per (prompt, draw), so a method and the base
  model share their noise: where QFD keeps the base token, its generation is identical to the base
  model's, token for token. A recording and its replays run the same engine (prefix caching off, piecewise
  CUDA graphs, deterministic Inductor, tuning caches copied from the recording), and a replay refuses to
  finish unless it reproduces every recorded token. Shards, draw blocks and engine settings in
  `configs/pairs.yaml` fix the batches; keep them.
- **Across GPU types the numerics differ** (bf16 kernels, Llama Guard verdicts on borderline cases). The
  paper's value-head data were generated on A100s and its recordings on several GPU types, so a rerun on
  other hardware gives other tokens and matches the paper within its confidence intervals, not to the last
  digit. Training (SFT, GRPO) is not deterministic even on one GPU (non-deterministic backward kernels);
  LAT directions vary in the last digits between processes, which can change a selection that is decided
  by a tie.

## QFD on your own model and task

QFD itself lives in the [`value-steer`](https://github.com/HenDav/value-steering) library (`value_steer.qfd`, installed by `env/build.sh`); this repository adds the paper's tasks, baselines and analysis on top of it. The baselines that run inside QFD's coupled sampler (VAS-Q, ARGS, the replay of LoRA adapters and activation addition, the steering hooks) are a subclass of the library's runner in `qfd/sampler/`.

- With a published head: `QHead.from_pretrained("HenDav/qfd-q-<task>-<model>")`, then `make_engine` and `generate` (see the library's README).
- Your own head: `value_steer.qfd.collect_features` samples the base model with vLLM and captures the hidden state of every sampled token, `train_q_head` trains the bilinear head on labelled generations, and `calibrate` sets the thresholds c(α) on validation generations. In this repository, `qfd/head/rollouts.py`, `label.py` and `train.py` run these steps for the paper's pairs, with the paper's judges in `qfd/judges/`.
- Generation for the paper's pairs: `python -m qfd.generate record` writes the base generation and QFD's generation at every α in one pass; `plain --group vasq=<β>` / `args=<w>` run the decoding baselines.
- Add a pair: a block in `configs/pairs.yaml` (model, sampling law, sets, caps, panels, shards, judge, head data) and, if new, a prompt formatter in `qfd/generate.py` (`format_prompt`) and a judge in `qfd/judges/`.

## Layout

```
configs/    pairs.yaml (every constant of the nine pairs), smoke.yaml, steering/ (selection settings)
data/       split definitions and test panels (row ids and hashes; no dataset text)
env/        build.sh and the two lock files
qfd/        config, data, generate, sampler/, head/, sft, grpo, steering/, judges/, metrics/, analysis/ (QFD itself: value_steer.qfd)
results/    the paper's per-generation records (Parquet) and throughput.csv
scripts/    run_pair.sh, plan.py (the stage commands), smoke_data.py
tests/      CPU unit tests: python -m pytest tests
```

## Citation

```bibtex
@article{davidov2026qfd,
  title  = {Q-Filtered Decoding: Tuning {LLMs} While Retaining Their Strengths},
  author = {Davidov, Hen and Einbinder, Bat-Sheva and Gal, Yarin and Romano, Yaniv and Teh, Yee Whye and Rebeschini, Patrick},
  year   = {2026}
}
```

## Licence

MIT (`LICENSE`); third-party code and data: `NOTICE`.
