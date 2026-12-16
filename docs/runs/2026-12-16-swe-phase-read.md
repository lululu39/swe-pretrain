# SWE four-head Chord readout checks

On 2026-12-16, the [original four-head configuration](2026-12-14-qwen3-340m-full-decay.md) and the two [Phase Read variants](../../baselines/qwen3_340m/README.md#phase-read-and-sw2) were checked on eight H100 80 GB GPUs. These were bounded tests. Neither new method has started a full run.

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
