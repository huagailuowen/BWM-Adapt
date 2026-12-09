from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


PUSH_BOX_FRICTION_CONTEXT_MU_MIN = 0.0
PUSH_BOX_FRICTION_CONTEXT_MU_MAX = 0.25
MASS_FRICTION_CONTEXT_MASS_SCALE_KG = 2.0


def normalize_push_box_friction_mu(mu: float) -> float:
    """
    Fixed oracle-C normalization for push-box friction experiments.

    The physical context C is one scalar. We map the expected coefficient range
    [0, 0.25] to [0, 1], so future 0.2/0.25 friction cases stay in-distribution.
    """
    mu_value = float(mu)
    if mu_value < 0:
        raise ValueError(f"friction_mu must be non-negative, got {mu_value}.")
    return (mu_value - PUSH_BOX_FRICTION_CONTEXT_MU_MIN) / (
        PUSH_BOX_FRICTION_CONTEXT_MU_MAX - PUSH_BOX_FRICTION_CONTEXT_MU_MIN
    )


@dataclass(frozen=True)
class PhysicalContextConfig:
    context_dim: int = 128
    model_dim: int = 1536
    num_tokens: int = 1
    hidden_dim: Optional[int] = None
    init_std: float = 0.0
    init_value: float = 0.0
    input_norm: str = "layernorm"
    projection: str = "mlp"
    temporal_position: str = "none"
    oracle_friction: bool = False
    oracle_mass_friction: bool = False


class OracleFrictionMapper(nn.Module):
    """Raw friction mu -> fixed mu/0.25 normalization -> a shared 32-D Z.

    No LayerNorm is applied to the scalar input: it would erase the signal.
    Biases and a nonlinear hidden layer preserve more than scalar magnitude
    before the downstream Z LayerNorm. Values above 0.25 are not clipped.
    """

    def __init__(self, context_dim: int = 32):
        super().__init__()
        self.register_buffer("mu_scale", torch.tensor(PUSH_BOX_FRICTION_CONTEXT_MU_MAX))
        self.net = nn.Sequential(
            nn.Linear(1, 128), nn.SiLU(), nn.Linear(128, context_dim), nn.Sigmoid()
        )

    def forward(self, mu: torch.Tensor) -> torch.Tensor:
        if mu.shape[-1] != 1:
            raise ValueError(f"Oracle friction requires a scalar mu, got {tuple(mu.shape)}.")
        if not bool(torch.isfinite(mu).all()) or bool((mu < 0).any()):
            raise ValueError("Oracle friction must be finite and non-negative.")
        return self.net(mu / self.mu_scale)


class OracleMassFrictionMapper(nn.Module):
    """[mass in kg, friction mu] -> [mass/2, mu/0.25] -> shared Z32.

    These scales are fixed, not fitted from batches. Inputs outside the nominal
    ranges are not clipped. Input LayerNorm is deliberately omitted: normalizing
    a two-scalar vector would discard physical magnitude information.
    """

    def __init__(self, context_dim: int = 32):
        super().__init__()
        self.register_buffer("mass_scale_kg", torch.tensor(MASS_FRICTION_CONTEXT_MASS_SCALE_KG))
        self.register_buffer("mu_scale", torch.tensor(PUSH_BOX_FRICTION_CONTEXT_MU_MAX))
        self.net = nn.Sequential(
            nn.Linear(2, 128), nn.SiLU(), nn.Linear(128, context_dim), nn.Sigmoid()
        )

    def forward(self, parameters: torch.Tensor) -> torch.Tensor:
        if parameters.shape[-1] != 2:
            raise ValueError(f"Oracle mass/friction requires [mass_kg, mu], got {tuple(parameters.shape)}.")
        if not bool(torch.isfinite(parameters).all()):
            raise ValueError("Oracle physical parameters must be finite.")
        if bool((parameters[..., 0] <= 0).any()) or bool((parameters[..., 1] < 0).any()):
            raise ValueError("Oracle mass must be positive and friction must be non-negative.")
        normalized = torch.stack(
            (parameters[..., 0] / self.mass_scale_kg, parameters[..., 1] / self.mu_scale), dim=-1
        )
        return self.net(normalized)


class BiasFreeMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, input_norm: str = "layernorm"):
        super().__init__()
        use_input_norm = str(input_norm).lower() != "none" and int(in_dim) != 1
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim) if use_input_norm else nn.Identity(),
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, out_dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PhysicalContextEncoder(nn.Module):
    """
    Project a latent physical-property code C into BWM conditioning channels.

    The default context starts at zero, so enabling the module is initially close
    to the base action-conditioned model. The projection weights are non-zero,
    which keeps gradients flowing into both the default C and the projectors.
    """

    def __init__(
        self,
        context_dim: int = 128,
        model_dim: int = 1536,
        num_tokens: int = 1,
        hidden_dim: Optional[int] = None,
        init_std: float = 0.0,
        init_value: float = 0.0,
        input_norm: str = "layernorm",
        projection: str = "mlp",
        temporal_position: str = "none",
        oracle_friction: bool = False,
        oracle_mass_friction: bool = False,
    ):
        super().__init__()
        if oracle_friction and oracle_mass_friction:
            raise ValueError("Select either friction-only or joint mass/friction oracle conditioning.")
        if context_dim <= 0:
            raise ValueError(f"context_dim must be positive, got {context_dim}.")
        if model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {model_dim}.")
        if num_tokens <= 0:
            raise ValueError(f"num_tokens must be positive, got {num_tokens}.")
        input_norm = str(input_norm).lower()
        if input_norm not in {"layernorm", "none"}:
            raise ValueError(f"input_norm must be layernorm or none, got {input_norm!r}.")
        projection = str(projection).lower()
        if projection not in {"mlp", "direct"}:
            raise ValueError(f"projection must be mlp or direct, got {projection!r}.")
        if projection == "direct" and int(context_dim) != int(model_dim):
            raise ValueError(
                "Direct physical-context projection requires context_dim == model_dim, "
                f"got context_dim={context_dim}, model_dim={model_dim}."
            )
        temporal_position = str(temporal_position).lower()
        if temporal_position not in {"none", "learned"}:
            raise ValueError(f"temporal_position must be none or learned, got {temporal_position!r}.")

        hidden_dim = int(hidden_dim or min(model_dim, max(context_dim * 4, 128)))
        self.config = PhysicalContextConfig(
            context_dim=int(context_dim),
            model_dim=int(model_dim),
            num_tokens=int(num_tokens),
            hidden_dim=hidden_dim,
            init_std=float(init_std),
            init_value=float(init_value),
            input_norm=input_norm,
            projection=projection,
            temporal_position=temporal_position,
            oracle_friction=bool(oracle_friction),
            oracle_mass_friction=bool(oracle_mass_friction),
        )
        self.oracle_mapper = (
            OracleMassFrictionMapper(context_dim) if oracle_mass_friction else
            OracleFrictionMapper(context_dim) if oracle_friction else None
        )
        self.default_context = nn.Parameter(torch.full((num_tokens, context_dim), float(init_value)))
        if init_std > 0:
            nn.init.normal_(self.default_context, mean=float(init_value), std=init_std)

        if projection == "direct":
            # The table entry is already one model-width environment token.
            # Identity paths isolate the effect of removing the shared MLP.
            self.token_projector = nn.Identity()
            self.mod_projector = nn.Identity()
        else:
            self.token_projector = BiasFreeMLP(context_dim, hidden_dim, model_dim, input_norm=input_norm)
            self.mod_projector = BiasFreeMLP(context_dim, hidden_dim, model_dim, input_norm=input_norm)
        if temporal_position == "learned" and num_tokens > 1:
            self.token_position_embedding = nn.Parameter(torch.zeros(num_tokens, model_dim))
            self.mod_position_embedding = nn.Parameter(torch.zeros(num_tokens, model_dim))
            nn.init.normal_(self.token_position_embedding, mean=0.0, std=0.02)
            nn.init.normal_(self.mod_position_embedding, mean=0.0, std=0.02)
        else:
            self.register_parameter("token_position_embedding", None)
            self.register_parameter("mod_position_embedding", None)

    @property
    def context_dim(self) -> int:
        return self.config.context_dim

    @property
    def model_dim(self) -> int:
        return self.config.model_dim

    @property
    def num_tokens(self) -> int:
        return self.config.num_tokens

    def _normalize_context(
        self,
        physical_context: Optional[torch.Tensor],
        *,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> torch.Tensor:
        if self.oracle_mapper is not None:
            if physical_context is None:
                expected = "[mass_kg, mu]" if self.config.oracle_mass_friction else "[mu]"
                raise ValueError(f"Oracle conditioning requires raw physical_context={expected}.")
            raw_mu = torch.as_tensor(physical_context, device=device, dtype=dtype)
            if raw_mu.ndim == 0:
                raw_mu = raw_mu.reshape(1, 1, 1)
            elif raw_mu.ndim == 1:
                raw_mu = raw_mu.reshape(1, 1, -1)
            physical_context = self.oracle_mapper(raw_mu)
        if physical_context is None:
            context = self.default_context.unsqueeze(0).expand(batch_size, -1, -1)
            return context.to(device=device, dtype=dtype)

        context = torch.as_tensor(physical_context, device=device, dtype=dtype)
        if context.ndim == 1:
            context = context.view(1, 1, -1)
        elif context.ndim == 2:
            if context.shape[-1] != self.context_dim:
                raise ValueError(
                    f"Expected physical_context last dim {self.context_dim}, got shape={tuple(context.shape)}."
                )
            if context.shape[0] == batch_size:
                context = context.unsqueeze(1)
            elif context.shape[0] == self.num_tokens or batch_size == 1:
                context = context.unsqueeze(0)
            else:
                raise ValueError(
                    "Ambiguous 2D physical_context. Use shape (B, C), (tokens, C), or (B, tokens, C); "
                    f"got shape={tuple(context.shape)} with batch_size={batch_size}."
                )
        elif context.ndim != 3:
            raise ValueError(
                "physical_context must have shape (C,), (tokens, C), or (B, tokens, C); "
                f"got shape={tuple(context.shape)}."
            )

        if context.shape[-1] != self.context_dim:
            raise ValueError(
                f"Expected physical_context last dim {self.context_dim}, got shape={tuple(context.shape)}."
            )
        if context.shape[1] != self.num_tokens:
            if context.shape[1] == 1:
                context = context.expand(-1, self.num_tokens, -1)
            else:
                raise ValueError(
                    f"Expected {self.num_tokens} physical context tokens, got {context.shape[1]}."
                )
        if context.shape[0] == 1 and batch_size != 1:
            context = context.expand(batch_size, -1, -1)
        elif context.shape[0] != batch_size:
            raise ValueError(
                f"physical_context batch size {context.shape[0]} does not match expected batch_size={batch_size}."
            )
        return context

    def forward(
        self,
        physical_context: Optional[torch.Tensor] = None,
        *,
        batch_size: int = 1,
        target_groups: int = 1,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device | str] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if target_groups <= 0:
            raise ValueError(f"target_groups must be positive, got {target_groups}.")

        dtype = dtype or self.default_context.dtype
        device = device or self.default_context.device
        context = self._normalize_context(
            physical_context,
            batch_size=int(batch_size),
            dtype=dtype,
            device=device,
        )
        token_emb = self.token_projector(context)
        if self.token_position_embedding is not None and token_emb.shape[1] == self.token_position_embedding.shape[0]:
            token_emb = token_emb + self.token_position_embedding.to(dtype=token_emb.dtype, device=token_emb.device).unsqueeze(0)

        if context.shape[1] == int(target_groups):
            mod_emb = self.mod_projector(context)
            if self.mod_position_embedding is not None and mod_emb.shape[1] == self.mod_position_embedding.shape[0]:
                mod_emb = mod_emb + self.mod_position_embedding.to(dtype=mod_emb.dtype, device=mod_emb.device).unsqueeze(0)
        else:
            pooled_context = context.mean(dim=1)
            mod_emb = self.mod_projector(pooled_context).unsqueeze(1).expand(-1, int(target_groups), -1)
        return token_emb, mod_emb


class LowRankResidualAdapter(nn.Module):
    def __init__(self, dim: int, rank: int = 16, gate_init: float = 0.0):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}.")
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.cond_norm = nn.LayerNorm(dim)
        self.cond_gate = nn.Linear(dim, 1, bias=False)
        nn.init.zeros_(self.cond_gate.weight)

    def forward(self, x: torch.Tensor, conditioning: Optional[torch.Tensor] = None) -> torch.Tensor:
        gate = self.gate
        if conditioning is not None:
            if conditioning.ndim == 3:
                conditioning = conditioning.mean(dim=1)
            if conditioning.ndim != 2 or conditioning.shape[-1] != x.shape[-1]:
                raise ValueError(
                    "Adapter conditioning must have shape (B, D) or (B, T, D); "
                    f"got conditioning={tuple(conditioning.shape)}, x={tuple(x.shape)}."
                )
            cond_gate = self.cond_gate(self.cond_norm(conditioning)).to(dtype=x.dtype)
            gate = gate.to(dtype=x.dtype) + cond_gate.view(cond_gate.shape[0], 1, 1)
        return x + gate * self.up(self.down(self.norm(x)))


class PhysicalResidualAdapterBank(nn.Module):
    """
    Lightweight trainable residual adapters for selected DiT blocks.

    This is deliberately independent from the token-injection C path: it supports
    the alternative experiment where test-time adaptation directly updates a
    small parameter subset while the Wan backbone stays frozen. It is a
    conservative parameter-adaptation baseline, not a direct implementation of
    TTT-E2E's updated-MLP design.
    """

    def __init__(
        self,
        dim: int,
        num_layers: int,
        rank: int = 16,
        layers: Optional[list[int]] = None,
        gate_init: float = 0.0,
    ):
        super().__init__()
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}.")
        selected = list(range(num_layers)) if layers is None else sorted(set(int(layer) for layer in layers))
        invalid = [layer for layer in selected if layer < 0 or layer >= num_layers]
        if invalid:
            raise ValueError(f"Adapter layer indices out of range for num_layers={num_layers}: {invalid}.")
        self.num_layers = int(num_layers)
        self.selected_layers = tuple(selected)
        self.adapters = nn.ModuleDict(
            {str(layer): LowRankResidualAdapter(dim=dim, rank=rank, gate_init=gate_init) for layer in selected}
        )

    def forward(
        self,
        layer_index: int,
        x: torch.Tensor,
        conditioning: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        key = str(int(layer_index))
        if key not in self.adapters:
            return x
        return self.adapters[key](x, conditioning=conditioning)
