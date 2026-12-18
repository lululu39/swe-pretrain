# Full Block Force on SWE-PreTrain

[Full Block Force](https://wandb.ai/yibozhong657-none/swe-pretrain/runs/956beb4a) uses [78de87d](https://github.com/lululu39/swe-pretrain/commit/78de87d2a6be39b8d65d696782df5d4274201d13). Its matched control is [SW Force](https://wandb.ai/yibozhong657-none/swe-pretrain/runs/97c3d698) at [7850a64](https://github.com/lululu39/swe-pretrain/commit/7850a64a3a7cf320c0723d384cebe07a431b9e61).

## Comparison

The control completed all 18,496 steps and saved its final checkpoint before the handoff. Its 495-session Dev scores were 0.110313 AgenticBPB (tool arguments), 0.097414 tool-call BPB, 0.195818 reply BPB, 0.109298 model BPB and 0.233369 overall BPB.

Full Block Force retains every completed block in the [Soft Force mechanism](../../baselines/qwen3_340m/README.md#full-block-force). There are eight blocks of three Transformer layers each. Block k uses the current unmixed Soft Force and k − 1 completed, normalized sums. The first three blocks have the same candidate sets as SW Force. Beginning with the fourth block the oldest sums remain available. The 42 zero-initialized queries use Adam. All 192 local Chord matrices use MuonH. The final readout remains the full-width RMSNorm of h. The 602,845,872 parameters, including the 340,177,584 outside the two vocabulary matrices, have identical shapes and initialization in both configurations.

The fused Triton write takes the history as a tuple of pointers, reuses the block sums across sublayers and recomputes softmax during backward. It avoids concatenating the history and materializing a per-token attention matrix. Accessing the earlier blocks adds work and storage as depth grows.

## Controls

The only changes to the recorded training config were method name and Git revision. Both runs start from scratch with eight H100s, BF16 states, no CPU offload, 32 sequences of length 32,768 per update and 19,394,461,696 training tokens. The model, residual, head and data seeds are 0, 1, 2 and 42. The full schedule uses peak rates 0.01 for MuonH and AdamH, 0.004 for Adam, the first 20% constant and the remaining 80% linear decay. Data fingerprints, software environment and LR values were checked against the control. Full Dev evaluation and resumable checkpoints remain at 6,166, 12,331 and 18,496.

## Validation and launch

The two variants matched exactly on the shared initialization test. The fused forward and backward paths passed the PyTorch reference comparison for all history lengths from zero to seven. The boundary test checked all 48 sublayers, the exact order of the previous snapshots, gradient connectivity and the position-only readout. On eight ranks a separate FSDP check found 644 finite backbone gradients and nonzero gradients for all 42 queries and all four terminal FFN projections.

Two full-shape smoke updates and two eight-session Dev evaluations passed. The second update used 46.49 GiB peak allocated per rank. Reloading step one reproduced step two's loss, model and optimizer tensors exactly on all ranks. At 10:01 Beijing time on 2026-12-18 the full run started from step zero. The first three losses were 12.24109, 9.94289 and 9.28805. All 42 queries updated on the first step. No other job is scheduled behind it.

## Early stop

The owner stopped this run on 2026-12-18 at 11:21 Beijing time. The last logged update was 1,800. Training ended before the first scheduled Dev evaluation and checkpoint. Logs and the original source revision remain available.
