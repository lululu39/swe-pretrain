# SWE-PreTrain Reference Baselines and Historical Ports

Every directory under `baselines/` (except `baselines/common/` and `baselines/qwen3_340m/`) is a self-contained SWE-PreTrain submission directory (`train.py` + `model.py`) that can be evaluated directly with `python -m swe_pretrain.judge` or packed with `python scripts/pack.py`. See [`../docs/BASELINES.md`](../docs/BASELINES.md) for the complete per-record table of dates, steps, clocked seconds, `dev` AgenticBPB scores, and reproduction commands.

The [Qwen3-340M residual experiment](qwen3_340m/README.md) runs from the repository root. It reuses the open-track trainer with a fixed 61,655-step schedule, a 15,414-step stop and the official Dev scorer.

---

## 1. Native Open-Track Baseline (`baselines/qwen3_130m`)

- **Architecture:** 154.2M-parameter Qwen3 Transformer (`22.8M` non-embedding parameters plus untied `128,256 x 512` `embed` and `lm_head`; directory named `qwen3_130m` from its 100K-vocab configuration; 6 layers, hidden 512, SwiGLU MLP 1792, 8 query/KV heads, head dim 64, QK RMSNorm, `hybrid_norm` pre/post RMSNorm, RoPE `theta = 500,000`, 32,768 sequence length, FlashAttention-3 varlen with per-document `cu_seqlens`).
- **Optimizer:** MuonH on Transformer block matrices (5-step Newton-Schulz, Nesterov momentum 0.95, Frobenius-norm-preserving step), AdamH on `lm_head`, and Adam on embeddings and RMSNorm weights, with time-aware linear decay inside the `900.0 s` clock.
- **Run command:**
  ```bash
  python -m swe_pretrain.judge --mode train --submission baselines/qwen3_130m --data ./swe_pretrain_data --out ./runs/qwen3_130m
  ```

---

## 2. Iso-Parameter Architecture Ablation Baselines (`baselines/arch/`, 9 entries)

Nine controlled ~130M-scale (`~22.8M` non-embedding parameters, `128,256`-vocab Marin / Llama 3 tokenizer, `32,768` sequence length) architecture-ablation entries sharing the exact `baselines/qwen3_130m` MuonH / AdamH / Adam trainer, `lr_mult = 1.0`, and `4,959`-step (`2.60B`-token) linear-decay schedule:

- **`inkling_2_mini_p1`** (`0.1759` Dev AgenticBPB) and **`inkling_2_mini_p1_nope`** (`0.1877`): single-pass (`loop_num_passes = 1`, 12 physical layers) dense adaptations of Thinking Machines Lab's Inkling 2 Mini with and without its input-conditioned `1,024`-lag relative position bias.
- **`gau_pp`** (`0.1863`) and **`gau_pp_ds`** (`0.1822`): 6-layer multi-head hybrid GAU (`MHGAU` + `SwiGLU`) trunk from the SWE-PreTrain speedrun autoresearch swarm, without and with `DualSurface` lexical slice sharing.
- **`qwen3_plus_value_embeds`** (`0.1968`), **`qwen3_plus_softcap`** (`0.1987`), **`qwen3_plus_attn_gate`** (`0.2024`), **`qwen3_plus_unet_skips`** (`0.2034`), and **`qwen3_plus_relu2`** (`0.2061`): single-component additions/replacements from `modded-nanogpt` on top of `baselines/qwen3_130m`.

Run any architecture-ablation entry with:
```bash
SWE_PRETRAIN_TRAIN_SECONDS=36000 SWE_PRETRAIN_WALL_SECONDS=38000 \
    python -m swe_pretrain.judge --mode train \
    --submission baselines/arch/inkling_2_mini_p1 \
    --data ./swe_pretrain_data --out ./runs/inkling_2_mini_p1
```

---

## 3. Historical Record Ports (`baselines/speedrun/`, `baselines/slowrun_tiny/`, `baselines/slowrun_limited/`, `baselines/slowrun_twohour/`)

Historical pretraining records from [`modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt) and [`slowrun`](https://github.com/qlabs-eng/slowrun) are ported under a unified **32,768-token context lock** (see [`../docs/PORTING_32K.md`](../docs/PORTING_32K.md) for the exact porting rules).

- **`baselines/speedrun/` (93 records):** `modded-nanogpt` Track 1 short records, running each record's original step count at 32K context:
  ```bash
  SWE_PRETRAIN_TRAIN_SECONDS=86400 SWE_PRETRAIN_WALL_SECONDS=90000 \
      python -m swe_pretrain.judge --mode train \
      --submission baselines/speedrun/01_2024-10-13_llmc \
      --data ./swe_pretrain_data --out ./runs/speedrun_01
  ```
- **`baselines/slowrun_tiny/` (15 records):** `slowrun` Tiny Track records (#01 through #15), running with the 900 s clocked cap, 100M-token session subset (`NC.slowrun_subset`), and time-aware progress schedule at 32K context:
  ```bash
  python -m swe_pretrain.judge --mode train \
      --submission baselines/slowrun_tiny/01_baseline \
      --data ./swe_pretrain_data --out ./runs/slowrun_tiny_01
  ```
- **`baselines/slowrun_limited/` (20 records):** `slowrun` Limited Compute Track records, running with the 3,600 s clocked cap, 100M-token session subset (`NC.slowrun_subset`), and time-aware progress schedule at 32K context:
  ```bash
  SWE_PRETRAIN_TRAIN_SECONDS=3600 SWE_PRETRAIN_WALL_SECONDS=5400 \
      python -m swe_pretrain.judge --mode train \
      --submission baselines/slowrun_limited/01_baseline \
      --data ./swe_pretrain_data --out ./runs/slowrun_limited_01
  ```
- **`baselines/slowrun_twohour/` (4 records):** `slowrun` Two-Hour Track records, running with the 7,200 s clocked cap, 100M-token session subset (`NC.slowrun_subset`), and time-aware progress schedule at 32K context:
  ```bash
  SWE_PRETRAIN_TRAIN_SECONDS=7200 SWE_PRETRAIN_WALL_SECONDS=9600 \
      python -m swe_pretrain.judge --mode train \
      --submission baselines/slowrun_twohour/01_baseline_mtp \
      --data ./swe_pretrain_data --out ./runs/slowrun_twohour_01
  ```
- **`baselines/common/`:** Holds `swe_pretrain_common.py` (32K chunking/packing loader, tokenizer wrapper, checkpoint I/O, row-chunked logit helper, and `train_curve.jsonl` logger) and `sync.sh` (copies `swe_pretrain_common.py` into every port directory so each port stays self-contained).

*(Includes 132 historical ports whose current code has passed automated audit gates G1–G6: 93 `speedrun`, 15 `slowrun_tiny`, 20 `slowrun_limited`, and 4 `slowrun_twohour`. Historical port `train.py` scripts preserve upstream top-level CUDA/distributed setup and expect to be invoked via `torchrun` on CUDA GPUs with SWE-PreTrain installed, as run by `python -m swe_pretrain.judge`. Tested reproduction stack: `torch 2.10+cu128` on 8xH100 Hopper `sm_90` GPUs; `pip install -e ".[baselines]"` installs optional offline `wandb` logging for slowrun ports, and CUDA toolkit headers in `$CUDA_HOME/include` or `/usr/local/cuda/include` are required by the 15 `torch.cuda._compile_kernel` ports: `speedrun` `#79`, `#81`–`#91` and `slowrun_tiny` `#13`–`#15`.)*

---

## 4. Upstream Licenses and Attribution

Each historical port preserves its upstream source files verbatim as `orig_*` and documents authorship, commit SHA, and adaptation hunks in `PORT.md` and `PORT.diff`; each `baselines/arch/*/` entry documents its upstream sources, authors, license notices, and `# SWE-PreTrain:` adaptations in `PORT.md`:

- **`modded-nanogpt` (`baselines/speedrun/`, `baselines/arch/qwen3_plus_*/`):** MIT License, Copyright (c) 2024 Keller Jordan (<https://github.com/KellerJordan/modded-nanogpt>), with individual record contributors credited in each port's `PORT.md`.
- **`llm.c` (upstream origin of `speedrun/01_2024-10-13_llmc`):** MIT License, Copyright (c) 2024 Andrej Karpathy (<https://github.com/karpathy/llm.c>).
- **`slowrun` (`baselines/slowrun_tiny/`, `baselines/slowrun_limited/`, `baselines/slowrun_twohour/`):** MIT License, Copyright (c) 2025 Q Labs (<https://github.com/qlabs-eng/slowrun>).
- **`nanochat` (upstream codebase modified by `slowrun`):** MIT License, Copyright (c) 2025 Andrej Karpathy (<https://github.com/karpathy/nanochat>).
- **`NextTransformer` (`baselines/arch/inkling_2_mini_p1*/`):** MIT License, Copyright (c) 2026 NextTransformer contributors (<https://github.com/Interactive-Active-AI/NextTransformer>).
- **`thinkingmachines/Inkling-2-Mini` and Hugging Face `transformers` `inkling2_loop` (`baselines/arch/inkling_2_mini_p1*/`):** Apache License 2.0, Copyright 2026 Thinking Machines Lab, Inc. and the HuggingFace Team (<https://huggingface.co/thinkingmachines/Inkling-2-Mini>, [`../LICENSES/Apache-2.0.txt`](../LICENSES/Apache-2.0.txt)).
