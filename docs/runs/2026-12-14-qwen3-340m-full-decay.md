# Qwen3-340M matched comparison with a complete 19.39B-token LR schedule

Training started on 2026-12-14 at 09:13:21 Beijing time on eight H100 GPUs. The original plan specified five SWE runs from scratch on [revision e7d7d32](https://github.com/lululu39/swe-pretrain/commit/e7d7d32c873c4a8d081a3571c422e0de7a62e5fc). Their W&B group is `Qwen3-340M-19B-full-decay-lr0.5-s0`. The [earlier partial-schedule runs](2026-12-13-qwen3-340m-residuals.md) are separate.

| Order | Method | W&B run ID | Start | Planned end |
| ---: | --- | --- | ---: | ---: |
| 1 | Vanilla | `0611a3b8` | 0 | 18,496 |
| 2 | ChordRes | `c90f3474` | 0 | 18,496 |
| 3 | Block AttnRes | `d118d1cb` | 0 | 18,496 |
| 4 | Four-head group-local ChordRes | `3ef3342e` | 0 | 18,496 |
| 5 | mHC | `4e38d015` | 0 | 18,496 |
| 6 | NextTransformer dense fixed-recursive mHC | `4ecba82f` | 33,500 | 46,875 |

## Chord normalization update

On 2026-12-15 at 21:07 Beijing time, the pending four-head ChordRes job was pinned to [revision 6bc48ee](https://github.com/lululu39/swe-pretrain/commit/6bc48ee4fb59a6efd9c544938096338ba4675388). Its W&B ID and position in the queue are unchanged. All other jobs retain their original revisions. Block AttnRes continued uninterrupted through the queue update.

The completed single-head run uses version 1. The pending four-head run uses version 2 with per-channel post-branch gains, FP32 lookahead normalization and gain application, and the baseline pre-branch ε of 1e-5. Soft Force retains τ = 0.05. The added 49,152 gains bring the four-head model to 602,802,864 parameters (340,134,576 excluding embeddings). The four-head job received one more change before launch. On 2026-12-15 at 21:38 Beijing time, its revision advanced to [9e894a9](https://github.com/lululu39/swe-pretrain/commit/9e894a9f75063a629d948491b4148151b314d9c2). This retains the normalization changes and draws the LM head with a separate generator at seed 2, keeping the reference distribution and scale. The other four methods retain the reference embedding and LM head initialization. Comparing the two Chord runs therefore includes head layout, normalization and initialization differences.

Eight GPUs replayed the first 32 training windows without optimizer updates. Relative to the normalization-only revision, the only changed tensor among 603 was `lm_head.weight`. First-batch cross-entropy fell from 29.6168 to 12.2441 nats. The number of positions that predicted a copy of the current token fell from 1,048,544 to 4. The full 24-layer model also passed an eight-rank FSDP forward and backward at length 256. A separate two-layer synthetic checkpoint test reproduced the second loss and all model parameters exactly after restore.

## Shared SWE settings

Use the [340M launcher](../../baselines/qwen3_340m/README.md) with `--lr-mult 0.5 --schedule-steps 18496 --stop-step 18496`. The recipe retains seed 0, data seed 42, 24 layers of width 1,024, BF16 activations, global batch 32 and 32,768 tokens per sequence. Each model consumes the same first 19,394,461,696 tokens in the training permutation. The [Flash data pin](../../AGENTS.md) is unchanged.

The learning rates peak at 0.01 for MuonH and AdamH and 0.004 for Adam. The 20% constant phase covers 3,700 steps. The 14,796-step linear decay finishes at the end of the budget. With the reference zero-based convention the last update uses 1/14,796 of the peak. The schedule length is part of checkpoint identity. All five runs save complete checkpoints and evaluate the 495 Dev sessions at 6,166, 12,331 and 18,496 updates. These milestones correspond to approximately one third, two thirds and all of the new schedule.

The final job resumes NextTransformer Loop mHC at 33,500 with the original configuration, 49.152B-token budget and W&B run. All nine checkpoint files passed SHA-256 checks before launch.
