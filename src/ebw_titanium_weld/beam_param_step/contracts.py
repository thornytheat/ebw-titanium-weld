"""Data contracts for micro-batch electron-beam penetration model optimization."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_PARAM_DIM: int = 5


class GradientFenceError(ValueError):
    """Raised when a gradient micro-batch violates active weld spec fencing."""


@dataclass(frozen=True)
class BeamOptimizerConfig:
    """Hyperparameters for penetration model micro-batch gradient steps."""

    base_lr: float = 0.05
    decay_rate: float = 0.15
    min_lr: float = 0.002
    clip_norm: float = 5.0
    l2_reg: float = 1e-4
    initial_bias: float = 18.0


@dataclass(frozen=True)
class BeamParamState:
    """Versioned model parameters and optimizer step state."""

    spec_version: int
    step_index: int
    weights: tuple[float, ...]
    staged_micro_batches: int
    staged_active_frames: int

    def to_dict(self) -> dict[str, object]:
        return {
            "spec_version": self.spec_version,
            "step_index": self.step_index,
            "weights": list(self.weights),
            "staged_micro_batches": self.staged_micro_batches,
            "staged_active_frames": self.staged_active_frames,
        }


@dataclass(frozen=True)
class BeamStepResult:
    """Diagnostic output from a committed penetration optimizer step."""

    spec_version: int
    step_index: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    mean_loss: float
    active_frames: int
    raw_gradient: tuple[float, ...]
    clipped_gradient: tuple[float, ...]
    updated_weights: tuple[float, ...]
    scaled_grad_sum: tuple[int, ...]
    scaled_weight_sum: int

    def to_dict(self) -> dict[str, object]:
        return {
            "spec_version": self.spec_version,
            "step_index": self.step_index,
            "effective_lr": self.effective_lr,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "was_clipped": self.was_clipped,
            "mean_loss": self.mean_loss,
            "active_frames": self.active_frames,
            "raw_gradient": list(self.raw_gradient),
            "clipped_gradient": list(self.clipped_gradient),
            "updated_weights": list(self.updated_weights),
            "scaled_grad_sum": list(self.scaled_grad_sum),
            "scaled_weight_sum": self.scaled_weight_sum,
        }
