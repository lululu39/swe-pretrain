# Qwen3-340M residual comparison at 30% of the training epoch

## Initial queue with LR multiplier 1.0

The initial serial queue started on 2026-12-13 at 17:43 Beijing time. Its first five jobs use [the same trainer at e79c09a](../../baselines/qwen3_340m/README.md) and an independent frozen checkout of that revision. At 18:23 Beijing time, the matched Vanilla control was queued immediately after ChordRes. The active trainer and all eight ranks continued without a restart. Queue order does not indicate completion.

| Order | Method | W&B run ID | Start | Planned end |
| ---: | --- | --- | ---: | ---: |
| 1 | ChordRes | `dac3c136` | 0 | 18,496 |
| 2 | Vanilla | `b2bbd5e8` | 0 | 18,496 |
| 3 | Block AttnRes | `938b7371` | 0 | 18,496 |
| 4 | Four-head group-local ChordRes | `be9e693f` | 0 | 18,496 |
| 5 | mHC | `f8d758b7` | 0 | 18,496 |
| 6 | NextTransformer dense fixed-recursive mHC | `4ecba82f` | 33,500 | 46,875 |

Each SWE run uses 8 H100 GPUs, BF16 activations, seed 0, data seed 42, and 32 packed sequences of 32,768 tokens per update. The schedule runs for 61,655 steps with 20% constant and 80% linear decay. The peak rates are 0.02 for MuonH and AdamH and 0.008 for Adam. The planned budget per SWE run is 19,394,461,696 input tokens. The official scorer covers 495 Dev sessions at steps 6,166, 12,331 and 18,496. Each milestone saves a resumable checkpoint. The full data mix uses the [documented Flash revision](../../AGENTS.md).

The [published Qwen3-340M curve](https://wenhaochai.com/exps/swe-pretrain.html#overtrain) supplies an external Vanilla reference for Dev AgenticBPB. The local Vanilla run shares the trainer, initialization of common weights, data order, optimizer settings and budget with the four residual variants. It serves as the matched control for training loss, the five BPB metrics, throughput and peak GPU memory.

## ChordRes early stop and Vanilla start

On 2026-12-13 at 22:29 Beijing time, the owner requested an early stop of ChordRes and an immediate start of Vanilla. The last logged ChordRes update was 7,000. Its complete checkpoint at 6,166 updates contains 6,465,519,616 input tokens of training progress, the optimizer, the data cursor and eight RNG states. The 495-session Dev AgenticBPB was 0.210893. The queue audit reported a failure because the planned 20% and 30% checkpoints were absent after the manual stop.

Vanilla started from scratch at 22:29:47 Beijing time. The two run configurations match apart from the residual method and parameter counts. Only the 10% evaluation is available for this ChordRes segment.

The owner stopped the initial queue on 2026-12-13 at 23:21 Beijing time. Vanilla last logged step 1,300 and did not reach the first checkpoint. The remaining SWE jobs in that queue were cancelled.

## Restart with LR multiplier 0.5

The new queue started on 2026-12-13 at 23:22:52 Beijing time. Four SWE runs start from the original initialization with separate run IDs, using [trainer revision b841eae](https://github.com/lululu39/swe-pretrain/commit/b841eae1b6c3988fd9cf303f253097a54025c502). Vanilla is excluded from this queue. The earlier Vanilla run uses a different learning rate and cannot serve as a matched control for these runs.

The only training change is `--lr-mult 0.5`. The peak learning rates are 0.01 for MuonH and AdamH and 0.004 for Adam. The 61,655-step schedule, stop at 18,496, three evaluation milestones, seeds, dataset and batch order remain unchanged. All eight ranks confirmed the new rates on the first update of ChordRes.

| Order | Method | W&B run ID | Start | Planned end |
| ---: | --- | --- | ---: | ---: |
| 1 | ChordRes | `622399c5` | 0 | 18,496 |
| 2 | Block AttnRes | `087dfcef` | 0 | 18,496 |
| 3 | Four-head group-local ChordRes | `0f2b4080` | 0 | 18,496 |
| 4 | mHC | `7751b945` | 0 | 18,496 |
| 5 | NextTransformer dense fixed-recursive mHC | `4ecba82f` | 33,500 | 46,875 |

This queue stopped on 2026-12-14 at 09:11 Beijing time. ChordRes last logged step 14,400 and retained checkpoints at 6,166 and 12,331. The [five-model comparison with a complete LR schedule](2026-12-14-qwen3-340m-full-decay.md) replaces both earlier queues and includes the pending Loop continuation.

## Loop continuation

The final job continues the earlier NextTransformer experiment on revision `053c6f624011115d4f51c0b302e7590779c64d02` with its original run ID, optimizer, data cursor, seed 42 and full evaluation protocol. The model and eight rank files passed SHA-256 validation before scheduling. The remaining CORE-22 evaluations are at 40,000 and 46,875.
