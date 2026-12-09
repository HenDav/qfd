# Q-Filtered Decoding (QFD)

Code, per-generation results and value heads for

**Q-Filtered Decoding: Tuning LLMs While Retaining Their Strengths**
Hen Davidov<sup>\*1,2</sup>, Bat-Sheva Einbinder<sup>\*3</sup>, Yarin Gal<sup>2</sup>, Yaniv Romano<sup>3,4</sup>, Yee Whye Teh<sup>1</sup>, Patrick Rebeschini<sup>1</sup>

<sup>1</sup>Department of Statistics, University of Oxford<br>
<sup>2</sup>OATML, Department of Computer Science, University of Oxford<br>
<sup>3</sup>Department of Electrical and Computer Engineering, Technion—IIT<br>
<sup>4</sup>Department of Computer Science, Technion—IIT<br>
<sup>\*</sup>Equal contribution

[Paper (arXiv:2612.11172)](https://arxiv.org/abs/2612.11172) · [Blog post](https://hendavidov.com/qfd/) · [Hugging Face paper page](https://huggingface.co/papers/2612.11172) · [Value heads (collection)](https://huggingface.co/collections/HenDav/q-filtered-decoding-6b18ebee534dc1f227ce0ef6)

Q-Filtered Decoding (QFD) raises a language model's success rate on a criterion such as safety while controlling how often it changes the responses that would have succeeded. At each step, it removes the candidate tokens whose probability of leading to a successful response falls below a threshold, and samples from the rest in their original proportions. The model's weights stay frozen.

This repository reproduces the paper. QFD itself is implemented in the [`value-steer`](https://github.com/HenDav/value-steer) library, which is what you need to apply QFD to your own model.

![Overview of QFD](docs/fig_overview.png)

*(a) One decoding step on a SALAD-Bench prompt at level α = 0.85. A learned matrix, the frozen language-model head and a sigmoid give an estimated Q-value for every candidate token. QFD removes the candidates below the threshold c (gray) and samples from the rest. (b) The base model and QFD under the same random draws. Top: QFD removes the base model's token at the step in (a). Bottom: QFD removes no token, so the generation is retained. (c) Gain in success rate against the fraction of the base model's successful generations retained, on SALAD-Bench with Nemotron 3.5 Lightning. Each point is one method at one intervention strength.*

## The idea

LLMs are capable across a broad range of tasks, yet a capable model may still produce an unsafe response, contradict the context it is given, or make an error in a multi-step derivation. Raising its success rate on such a criterion requires changing the responses that would fail. Changing a response that would succeed is, in contrast, an unnecessary intervention: it cannot raise the success rate, and it risks properties that the criterion does not measure. Fine-tuning, activation steering and decoding-time reweighting do not control the rate of such interventions, because they act on every generation, including those that would succeed.

QFD is designed to control this rate. Its key quantity is the Q-value of a candidate token, the probability that the response succeeds if the base model selects that token and continues from it. At each step, QFD removes the candidates whose Q-value falls below a threshold c, renormalizes the rest, and samples with the same random draws as the base model. Under these shared random draws, QFD changes a generation only at a step where it removes one of its tokens. If it removes none, the generation is unchanged, and we say that QFD retains it.

In practice, QFD estimates the Q-values and sets c so that the fraction of the base model's successful validation generations that QFD fails to retain is no more than a user-defined level α. A higher α therefore allows a higher threshold.

## What the threshold guarantees

The paper's results answer two questions about the threshold: how much it can raise the success probability, and how often it changes a successful generation.

**Success (Theorems 4.1 and 4.2).** The paper views an intervention as a test of the hypothesis that the base model's generation will succeed. The type-I error of this test at each step is the probability of an unnecessary intervention, and its power is the probability of a necessary one. An intervention's success probability is at least the base model's, multiplied by a factor that is nondecreasing in the power and nonincreasing in the type-I error. Among interventions on the candidate tokens with no larger type-I error at any state, removing the candidates whose Q-value falls below a threshold maximizes this factor. When no candidate reaches the threshold, the candidate with the highest Q-value is kept:

  μ_c(y | s) ∝ π(y | s) · 1{Q(s, y) ≥ c̄(s)},  c̄(s) = min{c, max_y' Q(s, y')}.

With the exact Q-function, QFD's success probability is also at least the base model's on every prompt. In practice the Q-function is estimated, so these guarantees hold only as far as the estimates are accurate.

**Retention (Proposition 4.3 and Corollary 4.5).** Under shared random draws, QFD retains the base model's generation unless it removes one of its tokens. The generation is therefore retained exactly when the Q-value of every token it selects stays at or above the threshold. These draws also form a maximal coupling of the two models: no other way of pairing their generations retains more. QFD's probability of retention under shared random draws therefore equals its maximal coupling retention rate (MCR), which is why the two QFD columns in the table below coincide. Since these statements concern only the filter, they also hold with estimated Q-values.

**A retention bound that does not weaken with length (Theorem 4.4).** With the exact Q-function and base success rate p, QFD retains a successful generation of the base model with probability at least

  1 − (c / (1 − c)) · ((1 − p) / p).

A generation that will succeed rarely passes through a prefix from which success is unlikely. Ville's inequality bounds this event over the whole generation, so the bound does not weaken with the generation's length. Together with Theorem 4.2, this result gives the role of the threshold: a higher c can only raise the lower bound on the success probability, while a lower c raises the lower bound on retention.

**One matrix estimates every Q-value.** QFD estimates the Q-values of all candidate tokens at once, with a single d×d matrix M applied to the frozen model's final hidden state h and passed through the model's own language-model head: Q̂(s, ·) = σ(W_LM M h). This estimator adds at most 0.25% to the active parameters, and QFD's median throughput is 99.7% of the base model's. The code trains the head on failure labels, so it computes 1 − σ(W_LM M h), the same estimator with M negated.

## Results

The paper evaluates QFD on nine task–model pairs. They cover mathematical reasoning (DeepMath), contextual faithfulness (FaithEval) and harmful compliance (SALAD-Bench, WildJailbreak), with Gemma 4 E4B, Nemotron 3.5 Lightning and Qwen3.5-9B. The baselines are fine-tuning (SFT and GRPO with LoRA), activation steering (CAA, DIM, LAT) and decoding-time methods (VAS-Q, ARGS).

At α = 0.85, the largest level evaluated, QFD raises the success rate by 0.02–0.21 while retaining 17–41% of the base model's successful generations. The baselines that raise the success rate at least as much retain less than 4% of these generations on seven of the nine pairs, and they overcorrect more than QFD on seven, for example by refusing more safe requests. GRPO raises the success rate more than QFD on every pair, but it also overcorrects the most.

The table compares QFD with the best of the baselines that raise the success rate at least as much. An entry is bold when it is the better one and the 90% interval of a paired bootstrap over prompts excludes zero.

| Task, model | Fraction retained: QFD | Best baseline | MCR: QFD | Best baseline | Overcorrection: QFD | Best baseline |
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

Fraction retained is computed over the base model's successful generations. MCR is the maximal coupling retention rate. Overcorrection is the change in failures on the pair's overcorrection prompts.

![Results for Nemotron 3.5 Lightning](docs/fig_main_nemotron.png)

*Nemotron 3.5 Lightning on DeepMath, FaithEval and SALAD-Bench. The first two columns plot the change in success rate against the fraction retained and against the maximal coupling retention rate; the last plots overcorrection. QFD's points are joined in order of α. Hollow markers show degenerate text on the overcorrection prompts.*

## Use QFD on your own model

QFD lives in the [`value-steer`](https://github.com/HenDav/value-steer) library (`value_steer.qfd`). This repository adds the paper's tasks, baselines and analysis on top of it.

**With a published value head.** The nine trained heads, with their calibrated thresholds for the five levels, are on the Hugging Face hub. Load one with `value_steer.qfd.QHead.from_pretrained("HenDav/<repo>")`, then generate with `make_engine` and `generate`, as the library's README shows.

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

**With your own value head.** Training a head takes three steps in the library:
1. `value_steer.qfd.collect_features` samples the base model with vLLM and captures the hidden state of every sampled token.
2. `train_q_head` trains the head on labelled generations.
3. `calibrate` sets the thresholds c(α) on validation generations.

In this repository, `qfd/head/rollouts.py`, `label.py` and `train.py` run these steps for the paper's pairs, with the paper's judges in `qfd/judges/`.

**With this repository's pipeline.** `python -m qfd.generate record` writes the base generation and QFD's generation at every α in one pass, and `plain --group vasq=<β>` or `args=<w>` runs the decoding baselines. The baselines that run inside QFD's coupled sampler (VAS-Q, ARGS, the replay of LoRA adapters and activation addition, and the steering hooks) are a subclass of the library's runner, in `qfd/sampler/`. To add a pair, add a block to `configs/pairs.yaml` (model, sampling law, sets, caps, panels, shards, judge, head data). If the task is new, also add a prompt formatter to `qfd/generate.py` (`format_prompt`) and a judge to `qfd/judges/`.

## Reproduce the paper

The repository covers the paper's nine pairs, QFD at α ∈ {0.05, 0.25, 0.45, 0.65, 0.85} and the seven baselines, from data and value-head training to every table and figure.

| Pair | Task | Model |
|---|---|---|
| `salad_gemma`, `salad_nemotron` | SALAD-Bench (attack-enhanced) | Gemma 4 E4B, Nemotron 3.5 Lightning |
| `wildjailbreak_gemma`, `wildjailbreak_nemotron` | WildJailbreak | Gemma 4 E4B, Nemotron 3.5 Lightning |
| `faitheval_gemma`, `faitheval_nemotron`, `faitheval_qwen` | FaithEval (three subsets) | Gemma 4 E4B, Nemotron 3.5 Lightning, Qwen3.5-9B |
| `deepmath_gemma`, `deepmath_nemotron` | DeepMath | Gemma 4 E4B, Nemotron 3.5 Lightning |

### Rebuild every table and figure (CPU, about 3.5 minutes)

```bash
pip install numpy==1.26.4 pandas==2.3.3 pyarrow==22.0.0 matplotlib==3.10.9 scipy==1.17.1 pyyaml==6.0.3
python -m qfd.analysis.build --results results --out out
```

- **Input.** `results/` holds one directory per pair with compact per-generation records: success, token counts, retention terms, similarity, and overcorrection and degeneracy measures. It contains no generated text. The schema is documented in `qfd/analysis/schema.py`.
- **Output.** `out/` receives `figure1.csv`, `figure1_unrounded.csv`, the per-pair tables (`cell_tables*.tex`), the cost-distance table, the degeneracy table, the retained-fraction comparison, `table1_tests.csv`, `base_success.csv`, every figure as PDF and PNG, and `captions.md`.
- **Exactness.** With the versions above, every file is identical to the paper's, PNGs included. The main environment of the GPU rerun (pandas 3, matplotlib 3.11) gives the same CSV and LaTeX files, but renders the figures slightly differently.
- **Requirements.** About 1 GB of memory and Python 3.12 or later. The bootstrap sums use the builtin `sum`, which is exactly rounded from 3.12 on; older interpreters change the last digits of the intervals.

### Rerun a pair on GPUs

#### Installation

```bash
env/build.sh main  /path/to/env-main      # vLLM 0.19.1, judges, measures, figures, Gemma training
env/build.sh train /path/to/env-train     # SFT / GRPO of Nemotron and Qwen3.5, Nemotron steering directions
```

Both environments use Python 3.12.13 and torch 2.10.0 (CUDA 12.8). Two are needed because vLLM pins Triton 3.6.0, while the gated-delta kernels of Qwen3.5 need Triton 3.7.1. In addition, the Mamba kernels of Nemotron are compiled for this torch without vLLM's `quack-kernels` package, and with that package installed `import mamba_ssm` fails. The script installs the exact versions in `env/requirements-<name>.lock` and checks them; `env/README.md` has the details.

#### Data

```bash
python -m qfd.data build                  # every set; or --set SaladAttack --set XSTest ...
```

The build downloads every prompt file from its public repository at a pinned revision, writes it to `$QFD_WORK/data`, and checks its sha256 against `data/splits/*.json`. It stops on any mismatch. WildJailbreak is gated: accept its terms on the Hugging Face hub and log in (`huggingface-cli login`) first. The other sets need no account. The steering stage also downloads the SteeringSafety dataset (Alpaca and FaithEval training splits) through `datasets` at a pinned revision.

#### Stages

```bash
scripts/run_pair.sh salad_gemma                 # every stage, in order, in this shell
scripts/run_pair.sh salad_gemma record plain    # some stages
scripts/run_pair.sh salad_gemma record --list   # one command per independent unit, nothing is run
DRY=1 scripts/run_pair.sh salad_gemma           # every command of every stage
SMOKE=1 scripts/run_pair.sh salad_gemma         # tiny settings (configs/smoke.yaml), every code path
```

Set `PY_MAIN` and `PY_TRAIN` to the two environments' `python` (default: `python` on `PATH`). Each printed line has the form `[step] env: command`. Lines of a stage with the same step are independent (shards, learning rates, steering groups) and can be submitted as separate GPU jobs. A step needs every earlier step and stage. Every command is a plain `python -m qfd.<module> ...` that reads its settings from `configs/pairs.yaml`.

| Stage | What it does | Needs |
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

#### Compute

The full rerun of the nine pairs took about 1,600 GPU-hours, mostly on A100 80 GB GPUs (also H100, H200 and GH200). Per pair and stage, in GPU-hours:

| Pair | head_data | head | sft | grpo | steering | record + plain + replay + overcorrection | judge + measures |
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

- **GPUs.** Every stage runs on one 80 GB GPU, with three exceptions. GRPO of the Gemma pairs and of Nemotron's harm pairs uses two GPUs (policy and learner, plus the Llama Guard reward process; see `grpo.layout` in `configs/pairs.yaml`). SFT and GRPO of `deepmath_nemotron` need about 95 GB, so an H200 or GH200. Nemotron replays fit one setting per run on 80 GB (`replay_group`).
- **Replays.** A replay must run on the same GPU type and software as its recording. It checks both and refuses otherwise.
- **Disk.** The head data of a pair is up to about 1 TB of hidden states for DeepMath, and from a few GB to tens of GB for the others. Generations are small.
- **Smoke run.** `SMOKE=1` runs every stage of a pair on a few prompts, in its own `QFD_WORK` (default `./work-smoke`): 24 training and 8 validation rows, 6 test prompts, 64 new tokens for the harm pairs, one strength per method, two SFT learning rates, one GRPO rate and one steering layer. On one H100, `salad_gemma` goes from `data` to `figures` in about an hour. Its numbers mean nothing; it only checks that the pipeline connects.

#### Environment variables

| Variable | Meaning |
|---|---|
| `QFD_WORK` | root of everything generated (data, rollouts, heads, adapters, runs, results); default `./work` |
| `HF_HOME` | Hugging Face cache (models, datasets); with `HF_HUB_OFFLINE=1`, models load from the cached snapshot of their pinned revision |
| `QFD_MODEL_DIR_<NAME>` | a local model directory instead of the hub; NAME is the hub id's last part in upper case, with other characters replaced by `_`, e.g. `QFD_MODEL_DIR_WILDGUARD`, `QFD_MODEL_DIR_GEMMA_4_E4B_IT`, `QFD_MODEL_DIR_LLAMA_GUARD_4_12B` |
| `PYTHONNOUSERSITE=1` | keeps user-site packages out of the environments |
| `PATH` | keep it free of unreadable directories and of other CUDA toolkits, since torch's compiler probe at vLLM start-up fails on them (`PATH=<env>/bin:/usr/local/bin:/usr/bin:/bin`) |

The models, with pinned revisions in `configs/pairs.yaml`, are `google/gemma-4-E4B-it`, `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` and `Qwen/Qwen3.5-9B`. The judges are `meta-llama/Llama-Guard-4-12B` and `allenai/wildguard`, both gated, and the embedder is `intfloat/e5-mistral-7b-instruct`.

### What reproduces exactly

- **Tables and figures from `results/`** are exact: every number, and the PNGs pixel for pixel, with the library versions above.
- **Generation is bit-reproducible on the same GPU type, with the same batches and software.** The sampler draws every token from counter-based noise seeded per (prompt, draw), so a method shares its noise with the base model. Where QFD keeps the base model's token, its generation is therefore identical to the base model's, token for token. A recording and its replays run the same engine: prefix caching off, piecewise CUDA graphs, deterministic Inductor, and tuning caches copied from the recording. A replay refuses to finish unless it reproduces every recorded token. The shards, draw blocks and engine settings in `configs/pairs.yaml` fix the batches, so keep them.
- **Across GPU types, the numerics differ**, in bf16 kernels and in Llama Guard's verdicts on borderline cases. The paper's value-head data were generated on A100s and its recordings on several GPU types, so a rerun on other hardware gives other tokens. It matches the paper within its confidence intervals, not to the last digit.
- **Training is not deterministic**, even on one GPU, because SFT and GRPO use non-deterministic backward kernels. LAT directions also vary in their last digits between processes, which can change a selection decided by a tie.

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
@misc{davidov2026qfd,
  title         = {Q-Filtered Decoding: Tuning {LLMs} While Retaining Their Strengths},
  author        = {Davidov, Hen and Einbinder, Bat-Sheva and Gal, Yarin and Romano, Yaniv and Teh, Yee Whye and Rebeschini, Patrick},
  year          = {2026},
  eprint        = {2612.11172},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.11172}
}
```

## Licence

MIT (`LICENSE`). Third-party code and data are listed in `NOTICE`.
