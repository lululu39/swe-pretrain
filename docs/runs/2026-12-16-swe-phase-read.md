# SWE four-head Chord readout checks

On 2026-12-16, the [original four-head configuration](2026-12-14-qwen3-340m-full-decay.md) and the two [Phase Read variants](../../baselines/qwen3_340m/README.md#phase-read-and-sw2) were checked on eight H100 80 GB GPUs. These checks preceded the two training runs below.

All three use the same 24-layer model, 32,768-token context, 32 sequences per update, BF16 states and original 21-source permutation. Seeds are 0 for the backbone, 1 for the Chord projections, 2 for the LM head and 42 for the data. The optimizer uses a multiplier of 0.5 and the 18,496-step schedule. Chord projections belong to MuonH. All SW2 queries start at zero in the AttnRes Adam group. No CPU offload was used. The environment was the existing PyTorch 2.9.1+cu128 and Triton 3.5.1 setup.

| Method | Parameters | Tokens/s | Peak GiB/rank | Smoke loss 1 | Smoke loss 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `chord_multihead` | 602,802,864 | 403,050 | 45.611 | 12.24404 | 11.10699 |
| `chord_phase` | 602,806,984 | 407,179 | 45.612 | 12.24404 | 11.10767 |
| `chord_phase_sw2` | 602,856,136 | 401,112 | 45.609 | 12.24281 | 11.35177 |

Throughput is the total token count divided by summed slowest-rank update times over steps 3–7 in a separate seven-update check with the production training path. Timing includes data loading and excludes scoring and checkpoint I/O. Peak refers to allocated GPU memory over those same steps. The sample is too short to establish a speed ranking or a convergence result.

## Verification

- Compared the fused read with PyTorch autograd for irregular lengths, non-uniform channel gains, one or two snapshots, trained-like nonzero queries and a single output control. Tested gradients to both snapshots, the current state, query, velocity and gains. The original one-head and four-head read/write checks also passed.
- Checked the 49 reads through 24 layers. The final read has the current position and the outputs after layers 21 and 18. The oldest position leaves the two-snapshot window on each rotation.
- Both 24-layer models passed eight-rank FSDP forward and backward checks at 256 tokens per rank. Gradients of the added projections and query parameters were finite and nonzero.
- The full-shape smoke test used deterministic FA3 backward. Each model completed two updates and two official eight-session Dev scoring passes. All five BPB metrics were finite and the causality, offset and tokenization checks passed. All 48 SW2 queries changed after the first update.
- Each rank restored checkpoint one and replayed update two. Loss, model tensors and optimizer state matched the uninterrupted result exactly.
- On the 32K input, the fused SW2 read used two tokens per Triton program, with no register spills observed in the selected forward or backward kernel. The original four-head read matched the prior implementation on the sampled forward and backward inputs.

## Full training queue

The two fresh runs use [revision 36a9d10](https://github.com/lululu39/swe-pretrain/commit/36a9d10a1652f919f9c734ca2d6f4f8d37f1630c) in the original SWE comparison group. Phase Read started at 23:10 Beijing time on 2026-12-16. Phase Read + SW2 follows on the same eight H100s. The previous mHC queue remains paused.

| Order | Method | W&B | Updates |
| ---: | --- | --- | ---: |
| 1 | `chord_phase` | [82d7695f](https://wandb.ai/yibozhong657-none/swe-pretrain/runs/82d7695f) | 18,496 |
| 2 | `chord_phase_sw2` | [a54566ea](https://wandb.ai/yibozhong657-none/swe-pretrain/runs/a54566ea) | 18,496 |

Both inherit the [completed four-head run](https://wandb.ai/yibozhong657-none/swe-pretrain/runs/3ef3342e) with the same data fingerprints, permutation and software environment. The recorded training configuration differs only in method, parameter counts and code revision. Each consumes 19,394,461,696 tokens, saves resumable checkpoints and evaluates 495 Dev sessions at 6,166, 12,331 and 18,496. The original 20% constant and 80% linear decay schedule applies. Both train 196 Chord projections with MuonH at peak 0.01. SW2 additionally trains 48 full-width queries initialized at zero in the AttnRes Adam group at peak 0.004, betas 0.9/0.98 and zero weight decay.

The first three production losses for Phase Read were 12.24404, 11.10729 and 9.53652. All eight ranks confirmed 196 MuonH projections and the reference data permutation.

## H100 kernel comparison and restart

The original Phase Read run stopped on request before its first checkpoint. Its last logged step was 300. The second job had not started. The new queue uses [9cd1587](https://github.com/lululu39/swe-pretrain/commit/9cd1587253aa3ed777a1d1d5c5d8f56bc286b930). Relative to 36a9d10, the only executable changes are launch dimensions in the two Chord kernels. The version 2 single-head read uses two tokens and two warps, and the four-head read uses four tokens and one warp per head. The corresponding write kernels use two warps and one warp. SW2 still uses two tokens and four warps where full-width attention is active. Version 1 keeps its original launch dimensions.

Both versions trained on identical batches from step zero for seven updates per method with alternating order across methods. Each rate below divides the tokens in steps 3–7 by the sum of the slowest-rank step times. Memory is peak allocated GiB per rank over those steps. These short checks include training data loading, the backward pass, distributed communication and optimizer updates. They exclude compilation warmup, checkpoint I/O and evaluation.

| Method | Original tokens/s | New tokens/s | Throughput change | Peak GiB before / after |
| --- | ---: | ---: | ---: | ---: |
| Chord v2 | 425,049 | 428,620 | +0.84% | 45.502 / 45.504 |
| MH-Chord v2 | 406,520 | 430,288 | +5.85% | 45.608 / 45.608 |
| Phase Read | 406,388 | 429,924 | +5.79% | 45.619 / 45.620 |
| Phase Read + SW2 | 400,303 | 415,295 | +3.75% | 45.616 / 45.616 |

The single-head throughput difference is small relative to step variability. The isolated four-head read fell from 0.659 to 0.363 ms for forward and backward combined. The four-head write fell from 0.299 to 0.117 ms forward and 0.611 to 0.294 ms backward, excluding the unchanged final reduction of channel gain gradients. The selected SW2 window read took 0.738 ms for forward and backward combined. These are medians across eight GPUs for synthetic 32K inputs.

### Numerical checks

The arithmetic, normalization order and tensor dtypes are unchanged. Different floating-point reduction trees change some BF16 rounding decisions. On 32,768 synthetic positions per rank the largest relative L2 differences across 176 forward tensors and 592 gradient tensors were 1.19e-5 and 2.18e-5. Both implementations used the same inputs and upstream gradients. The independent PyTorch reference tests also passed.

The following comparisons used all 24 layers, eight FSDP ranks, 256 synthetic tokens per rank and the same random upstream gradient on the final hidden states. Gradients are aggregated over the backbone, excluding the unused LM head. These measure accumulation of numerical differences through depth.

| Method | Hidden relative L2 | Hidden cosine | Gradient relative L2 | Gradient cosine |
| --- | ---: | ---: | ---: | ---: |
| Chord v2 | 0.007147 | 0.999974 | 0.012761 | 0.999919 |
| MH-Chord v2 | 0.007878 | 0.999969 | 0.013872 | 0.999904 |
| Phase Read | 0.007878 | 0.999969 | 0.013898 | 0.999903 |
| Phase Read + SW2 | 0.006210 | 0.999981 | 0.010241 | 0.999948 |

Both Phase variants separately passed two full-shape updates, two official eight-session Dev evaluations and a deterministic checkpoint replay. Each rank reproduced the second loss, model tensors and optimizer state exactly after loading checkpoint one with the optimized kernels. All 48 SW2 queries updated. The new plans match the original data, seeds, environment, model settings, optimizer, evaluation milestones and complete LR schedule. Both begin at zero.

### Replacement queue

[Phase Read c45143d9](https://wandb.ai/yibozhong657-none/swe-pretrain/runs/c45143d9) started at 23:44 Beijing time on 2026-12-16. [Phase Read + SW2 a54566ea](https://wandb.ai/yibozhong657-none/swe-pretrain/runs/a54566ea) retained the unused ID from the previous plan and is scheduled second. Each run uses 18,496 updates. Both mHC jobs remain paused.

The first three training losses were 12.24405, 11.10724 and 9.53690. All eight ranks confirmed the original data permutation, 196 MuonH projections and the expected learning rates on the first update.
