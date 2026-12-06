# Environments

Two environments, both Python 3.12.13 with torch 2.10.0 (CUDA 12.8 wheels) and transformers 5.14.1.

- `main`: sampling with vLLM 0.19.1, judges, measures, figures, and all training for Gemma. Triton 3.6.0;
  sacreBLEU 2.4.3 for the BLEU similarity measure.
- `train`: SFT and GRPO for Nemotron and Qwen3.5, and steering directions for Nemotron (the stages that run
  these models through `transformers`). Triton 3.7.1, `fla-core` / `flash-linear-attention` 0.5.2 (the
  gated-delta kernels of Qwen3.5), `mamba_ssm` 2.3.2.post1 and `causal_conv1d` 1.7.0 (the Mamba kernels of
  Nemotron), and no `quack-kernels`.

`configs/pairs.yaml` names the environment of each training stage (`train_env`, `steering.env`).

```bash
env/build.sh main  /path/to/env-main
env/build.sh train /path/to/env-train     # compiles the Mamba packages: needs gcc, and conda or CUDA_HOME
```

The script installs exactly the versions in `requirements-<name>.lock` (no dependency resolution), imports
the stack, and compares `pip list` with the lock. The QFD sampler, head training and calibration come from the
`value-steer` library (`value_steer.qfd`), installed from the git commit named in the lock files (git must be
on PATH). It needs about 12 GB per environment and internet access
to PyPI and download.pytorch.org.

Requirements that are easy to miss:

- Run with `PYTHONNOUSERSITE=1`. Packages in the user site shadow the environment's.
- The two environments cannot be merged. vLLM pins Triton 3.6.0; the gated-delta kernels need 3.7.1 for
  their backward pass. With `quack-kernels` installed, `import mamba_ssm` fails and `transformers` falls back
  to a Nemotron implementation without the kernels, which does not fit in GPU memory.
- `mamba_ssm` and `causal_conv1d` have no wheels for this stack. They are compiled from the PyPI source
  archives (sha256 checked) against the installed torch with nvcc 12.8, for compute capability 9.0
  (`TORCH_CUDA_ARCH_LIST` overrides it).
- conda's own `setuptools`, `wheel` and `packaging` are removed before pip installs the locked versions;
  left in place, the two copies mix and `import vllm` fails.
- pip's temporary files go to `<prefix>.build`, not to `/tmp`.
