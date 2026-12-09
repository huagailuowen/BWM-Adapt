# Event80 oracle-friction Z32 ablation

Raw physical friction is provided during both training and oracle evaluation:

`mu -> mu / 0.25 -> Linear(1,128) -> SiLU -> Linear(128,32) -> Sigmoid -> Z32`

The fixed normalization is `mu_normalized = mu / 0.25`, mapping `[0,0.25]`
to `[0,1]`. It is implemented in `OracleFrictionMapper`, with no clipping and
no scalar LayerNorm. Biases and the nonlinear hidden layer prevent the shared
32-D LayerNorm from discarding all information as a scalar-only rescaling.
The existing Z32 token and modulation projectors are unchanged. There is no
background latent and no independent, learnable per-friction lookup table.

Earlier oracle-C1 experiments used the same normalization, but had 81-frame
chunks and directly injected a 1-D C. They are not this matched Z32 ablation.

| Field | Setting |
|---|---|
| Reference | Event80 Ours `88823/step7272`, active-35 pool |
| Data | Original single-background Event80; 80 frictions x 10 actions |
| Training pool | Same 35 active groups, identical nested-uniform order; 45 held out |
| Chunk | Frames 65-105 inclusive, 41 frames, both camera views |
| Batch | 2 GPUs; 4 friction x 4 common actions per rank; 32 clips/update |
| Initialization | Original BWM `ckpt/BLM/step-12000.safetensors`, Wan2.2-TI2V-5B components |
| Budget | High-priority `yejin`, 24 hours, safe final save at 23 hours |
| Initial phase | 300 model updates, first 100 linear LR warmup; mapper also trains |
| Curriculum | Initial 5, add 5, cap 35; original 1000-step cycles |
| Cycle | New-group mapper 200; all-active mapper 200; model 200; mapper 200; model 200 |
| After 7300 | Alternate all-active mapper 200 / model 200 |
| LR | `1e-5` for network parameters, including the shared oracle mapper |
| Loss | Original full-frame flow matching, random timestep/noise, no ROI changes |
| Save | Every 200 updates plus final save; complete model, mapper, derived Z table; latest two pairs |

In mapper-only phases, sampling follows the original new/all-active pools and
the backbone and downstream projectors freeze. In model-only phases after
the first 300 steps, the oracle mapper freezes. Its weights are shared, so an
update can change Z for all friction values. The original `0.03/0.15` rates
apply to free latent vectors and are deliberately not reused for neural weights.
This is an oracle representation ablation, with this optimizer difference
explicitly recorded; it does not establish a test-time adaptation result.

The generated metadata adds `physical_context=[raw_mu]` without reordering
the original rows. Standard `scripts/infer.py --config <oracle-config>` can
therefore evaluate known and held-out friction values using the same mapper.
The context table is an analysis export of the mapping, not an optimization
input. Do not pass that Z table as raw physical-context input to oracle mode.

CPU checks cover scalar normalization, non-erased conditioning, gradients,
invalid inputs, state round-trip and the legacy mode. The optional dual-GPU
smoke mode covers actual flow loss at steps 1/301/501/701, DDP phase switches,
frozen gradients and a complete checkpoint round-trip.

On 2026-11-06, the user requested cancelling queued smoke job 159465 and
running formal job 159466 independently. The smoke job was cancelled before
starting, and the formal job's `afterok` dependency was removed. CPU preflight
checks passed; standalone GPU smoke results are not available. Monitor the
formal two-GPU high-priority job through more than 500 stable optimizer steps.
