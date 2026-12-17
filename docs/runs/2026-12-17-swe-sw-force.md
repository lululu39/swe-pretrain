# MH-Chord with a window over Soft Forces

[Implementation and equations](../../baselines/qwen3_340m/README.md#four-head-chord-with-a-soft-force-window) · [Matched MH-Chord control](https://wandb.ai/yibozhong657-none/swe-pretrain/runs/3ef3342e)

The position-window [SW2 run](https://wandb.ai/yibozhong657-none/swe-pretrain/runs/6bedbac1) was stopped on request on December 17 at 20:44 Beijing time. The last logged update was 15,550. Checkpoint weights, optimizer and RNG states at 6,166 and 12,331 were removed. The training logs, per-session Dev scores and configuration records were retained. The position-window code remains available at [40d68dc](https://github.com/lululu39/swe-pretrain/tree/40d68dc91f42c4bb7b5314a78289854e0ce1c3a3).

## Scope

Only bounded tests ran for `chord_multihead_sw_force`. They used the same 21-source training mix, tokenizer, eight H100 80 GB GPUs, 24 layers, BF16 states, 32 sequences of 32,768 tokens per update and no CPU offload. The model, Chord projection, output head and data seeds are 0, 1, 2 and 42. The environment matches the control, including PyTorch 2.9.1+cu128 and Triton 3.5.1. All 18,496 learning rates were checked against the original schedule with multiplier 0.5. Peak rates are 0.01 for MuonH and AdamH and 0.004 for Adam.

The model has 602,845,872 total parameters and 340,177,584 outside the embedding and LM head. Its 192 Chord matrices remain in MuonH. The only added parameters are 42 zero-initialized full-width queries in Adam. There is no final depth query. The first block has no completed history, and the final block consumes two previous snapshots without accumulating an unused sum.

## Checks

- Compared the fused forward and reverse passes with an independent PyTorch implementation for zero, one and two available blocks, with nonuniform gains, zero velocity, zero force and an irregular token count. Checked gradients to both cached blocks, the running sum, current branch, query, gains, controls and both Chord states.
- Traced all 48 sublayers, seven full-width block norms, history eviction and the terminal position-only readout. The final sublayer of a block contributes its raw Soft Force to the sum independently of that sublayer's attention weights.
- With the window disabled, the sampled single-head and four-head reads and writes matched the previous kernels exactly on eight ranks, including gradients.
- A separate 24-layer FSDP check on 256 synthetic tokens per rank produced finite backbone gradients and nonzero gradients on all 42 queries and four terminal FFN projections.
- For the two-block write, moving Chord gradient stores ahead of the attention backward reduced median forward and backward time from 1.121 to 0.966 ms on 32K synthetic inputs. Four warps avoided spills. The native BF16 block norm matched the explicit FP32 reference on sampled forward and backward tensors and retained a BF16 input for backward.
- Two full 32K smoke updates ran with deterministic FA3 backward. All 42 queries updated on step one. Updates one and two had losses 12.23589 and 9.99132. Two official eight-session Dev evaluations passed all control checks with five finite BPB metrics. Restoring checkpoint one reproduced the second loss, model tensors and optimizer state exactly on all eight ranks. The BF16 block norm reduced second-step peak allocation from 46.92 to 46.49 GiB per rank without changing either smoke loss or Dev score.

## Short throughput check

Both methods ran seven updates from scratch on the same training windows with ordinary training kernels. Throughput divides tokens in steps 3–7 by the sum of the slowest-rank times for those updates. The timings include data loading and optimizer updates and exclude evaluation, checkpoint writes and tracking. The measurements describe startup and cannot establish convergence.

| Method | Tokens/s | Peak GiB per rank | Step 2 loss | Step 7 loss |
| --- | ---: | ---: | ---: | ---: |
| `chord_multihead` | 425,323 | 45.611 | 11.10758 | 7.82369 |
| `chord_multihead_sw_force` | 414,498 | 46.487 | 9.99157 | 7.39106 |

The throughput change relative to MH-Chord was -2.55%. The peak memory change was +0.876 GiB per rank.
