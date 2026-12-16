# SWE Qwen3-340M learning rate diagnostic

The [full decay comparison](2026-12-14-qwen3-340m-full-decay.md) is paused after the requested early stop of [zero-init Adam](https://wandb.ai/yibozhong657-none/swe-pretrain/runs/8e1d99e4). That run completed step 12,331 and the 495-session Dev evaluation. Its AgenticBPB was 0.132898 and its all-token BPB was 0.259590. The checkpoint contains the model, optimizer, eight RNG files, tokenizer and data cursor. Both mHC jobs remain paused.

## Paired continuation

The independent [constant-LR run](https://wandb.ai/yibozhong657-none/swe-pretrain/runs/53ad7eff) started on 2026-12-16 at 22:00 Beijing time. It resumes the [original MuonH four-head run](https://wandb.ai/yibozhong657-none/swe-pretrain/runs/3ef3342e) at step 12,331. The parent checkpoint had Dev AgenticBPB 0.130773 and all-token BPB 0.257039. The diagnostic uses [revision 002cf6b](https://github.com/lululu39/swe-pretrain/commit/002cf6bbebf5828034e5e33a1367f125dcf24bab). The parent remains intact.

- The original 24-layer, 1,024-wide model uses four local heads, version 2 Chord normalization and independent LM head seed 2. All 192 Chord projections remain in MuonH.
- All ranks restore the optimizer state and RNG. The original permutation starts the continuation at global window 394,592, with data seed 42 and model seed 0. The BF16 trainer consumes 32 sequences of 32,768 tokens per global update on eight H100 GPUs, with no CPU offload. The environment and lockfile match the parent.
- The sole schedule change holds MuonH and AdamH at 0.004167342525006759 and Adam at 0.0016669370100027034, the rates used by the last completed update. Steps 12,332 through 18,496 consume an additional 6,464,471,040 tokens. The full budget remains 19,394,461,696 tokens.
- The first resumed loss, measured before the first new update, was 0.6316982507705688 across all ranks. It matched the previous independent replay of the same checkpoint and batch.
- Compare training CE on common logged steps and final Dev AgenticBPB and all-token BPB with the parent. This single-seed branch measures sensitivity of MH-Chord to continuing decay. There is no paired constant-LR Vanilla branch.

Run inside the original environment with the data root, original 12,331-step checkpoint and a fresh output directory.

```bash
bash baselines/qwen3_340m/run.sh --method chord_multihead --data "$DATA" --out "$OUTPUT" \
  --resume "$PARENT_CHECKPOINT" --freeze-lr --stop-step 18496 --schedule-steps 18496 --lr-mult 0.5
```
