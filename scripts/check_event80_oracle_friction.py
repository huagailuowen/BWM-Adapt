#!/usr/bin/env python3
"""CPU checks for oracle conditioning, gradients and serialization."""
import importlib.util
import io
from pathlib import Path
import sys

import torch

path = Path(__file__).resolve().parents[1] / "wan_video_action/models/physical_context.py"
spec = importlib.util.spec_from_file_location("oracle_physical_test", path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
torch.manual_seed(20260708)
encoder = module.PhysicalContextEncoder(context_dim=32, model_dim=64, num_tokens=1, hidden_dim=128, oracle_friction=True)
mu = torch.tensor([[[0.0]], [[0.05]], [[0.2]], [[0.25]]], requires_grad=True)
z = encoder.oracle_mapper(mu)
assert z.shape == (4, 1, 32)
assert bool(((z > 0) & (z < 1)).all())
tokens, modulation = encoder(mu, batch_size=4, target_groups=11)
assert tokens.shape == (4, 1, 64) and modulation.shape == (4, 11, 64)
assert not torch.allclose(tokens[1], tokens[2]), "Scalar signal was erased."
(tokens.square().mean() + modulation.square().mean()).backward()
assert mu.grad is not None and bool((mu.grad.abs() > 0).all())
assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in encoder.oracle_mapper.parameters())
for raw in (torch.tensor([-0.1]), torch.tensor([float("nan")]), torch.tensor([float("inf")]), torch.ones(32)):
    try:
        encoder(raw)
    except ValueError:
        pass
    else:
        raise AssertionError(f"Invalid input accepted: {raw}")
try:
    encoder()
except ValueError:
    pass
else:
    raise AssertionError("Missing friction silently used a default latent.")
buffer = io.BytesIO()
torch.save(encoder.state_dict(), buffer)
buffer.seek(0)
restored = module.PhysicalContextEncoder(context_dim=32, model_dim=64, hidden_dim=128, oracle_friction=True)
restored.load_state_dict(torch.load(buffer, weights_only=True), strict=True)
assert torch.equal(tokens.detach(), restored(mu.detach(), batch_size=4, target_groups=11)[0])
legacy = module.PhysicalContextEncoder(context_dim=32, model_dim=64)
assert legacy.oracle_mapper is None
assert legacy(torch.zeros(32), target_groups=11)[0].shape == (1, 1, 64)
assert module.normalize_push_box_friction_mu(0.25) == 1.0
print("[cpu_pass] raw-mu normalization, Z32, two injection branches, gradients, invalid inputs, checkpoint round-trip, legacy mode")
