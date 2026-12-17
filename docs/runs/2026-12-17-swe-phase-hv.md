# SWE Phase Read conditioned on position and velocity

We stopped the [position-conditioned Phase run](https://wandb.ai/yibozhong657-none/swe-pretrain/runs/c45143d9) on request after its last 13,850-step log entry. The 6,166 and 12,331 checkpoints remain available. The controller stopped before SW2 started.

The new [Phase HV run](https://wandb.ai/yibozhong657-none/swe-pretrain/runs/2c193d36) uses [68e8f44](https://github.com/lululu39/swe-pretrain/commit/68e8f444fe8102ab48cec7047712aa3ab27b0266) and started from scratch on 2026-12-17 at 09:11 Beijing time. [SW2](https://wandb.ai/yibozhong657-none/swe-pretrain/runs/a54566ea) remains second with its original configuration and revision 9cd1587.

Only the [terminal coefficient](../../baselines/qwen3_340m/README.md#phase-read-and-sw2) now depends on velocity as well as position. The extra four 1 × 256 projections use the same nonzero Chord initialization and MuonH as the position projections. The four additional Adam scales start at 0.01. This adds 1,028 parameters and keeps one coefficient per head. The 48 sublayer gates remain position-conditioned. The shared parameters initialize identically to the original Phase run.

The [previous protocol](2026-12-16-swe-phase-read.md) is unchanged. Eight H100s train 24 layers with BF16 states, 32 sequences per step, a 32,768-token context and no CPU offload. Seeds are 0 for the backbone, 1 for Chord, 2 for the LM head and 42 for the data. The data fingerprints, permutation, environment and complete 18,496-step LR schedule match the preceding run. Peak rates are 0.01 for MuonH and AdamH and 0.004 for Adam. Checkpoints and full Dev scores are scheduled at 6,166, 12,331 and 18,496 updates.

## Verification

- Eight-rank CUDA checks compared the fused read with automatic differentiation on irregular shapes and unequal velocity scales. They covered the direct velocity gradient, the coefficient path and the learnable gain. The existing Chord and SW2 checks also passed.
- A separate 24-layer FSDP check at 256 tokens per rank produced finite backbone gradients and nonzero gradients on all 15 parameters checked in the terminal projections and readout.
- Two full-shape deterministic smoke updates produced losses of 12.24405 and 11.10812. The second used 45.61 GiB peak allocated memory per rank. Both eight-session Dev checks passed causality, roundtrip and offset tests with finite scores. All new parameters updated on the first step.
- Restoring checkpoint one reproduced the second loss, model tensors and optimizer state exactly on every rank.

The first three production losses were 12.24405, 11.10739 and 9.53724. All eight ranks verified the 200 Chord matrices in MuonH, the four velocity scales in Adam, their first updates and the expected data permutation.
