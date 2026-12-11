"""Latent-space implementations of EchoEdit and EchoEdit+."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

Velocity = Callable[[Tensor, Tensor], Tensor]
Coupling = Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]
EditOutput = Tensor | tuple[Tensor, Tensor]


@dataclass(frozen=True)
class EditConfig:
    """Sampling settings; ``n_max`` and ``n_min`` count from the clean end."""

    steps: int = 28
    n_max: int | None = None
    n_min: int = 0
    n_avg: int = 1
    eta: float = 1.0

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError("steps must be positive")
        if not 0 <= self.n_min <= self.active_steps <= self.steps:
            raise ValueError("expected 0 <= n_min <= n_max <= steps")
        if self.n_avg < 1:
            raise ValueError("n_avg must be positive")
        if not math.isfinite(self.eta) or self.eta < 0:
            raise ValueError("eta must be finite and nonnegative")

    @property
    def active_steps(self) -> int:
        return min(24, self.steps) if self.n_max is None else self.n_max


DEFAULT_EDIT_CONFIG = EditConfig()


@dataclass
class EditStats:
    """Counts of guided velocity calls, not individual network batch elements."""

    source_evaluations: int = 0
    target_evaluations: int = 0


def _interpolate(clean: Tensor, noise: Tensor, sigma: Tensor) -> Tensor:
    return (1 - sigma) * clean + sigma * noise


def _translation(source, edited, source_noisy, noise, sigma):
    return edited + source_noisy - source


def _shared_noise(source, edited, source_noisy, noise, sigma):
    return _interpolate(edited, noise, sigma)


@torch.no_grad()
def _integrate(
    source: Tensor,
    sigmas: Tensor,
    source_velocity: Velocity,
    target_velocity: Velocity,
    coupling: Coupling,
    config: EditConfig,
    generator: torch.Generator | None,
    return_middle: bool,
    stats: EditStats | None,
) -> EditOutput:
    if sigmas.shape != (config.steps + 1,):
        raise ValueError(
            "sigmas must be a one-dimensional schedule of steps + 1 points"
        )
    sigmas = sigmas.to(device=source.device, dtype=torch.float32)
    state = source.clone()
    middle = None
    first_step = config.steps - config.active_steps
    refinement_start = config.steps - config.n_min
    middle_after = (config.active_steps + 1) // 2

    def draw_noise() -> Tensor:
        if generator is None:
            return torch.randn_like(source)
        return torch.empty_like(source).normal_(generator=generator)

    for step in range(first_step, config.steps):
        sigma = sigmas[step]
        delta_sigma = sigmas[step + 1] - sigma
        if step < refinement_start:
            residual = torch.zeros_like(source, dtype=torch.float32)
            for _ in range(config.n_avg):
                noise = draw_noise()
                source_noisy = _interpolate(source, noise, sigma)
                target_noisy = coupling(source, state, source_noisy, noise, sigma)
                source_value = source_velocity(source_noisy, sigma)
                target_value = target_velocity(target_noisy, sigma)
                residual += (target_value - source_value).float() / config.n_avg
                if stats is not None:
                    stats.source_evaluations += 1
                    stats.target_evaluations += 1
            velocity = residual
        else:
            if step == refinement_start:
                noise = draw_noise()
                source_noisy = _interpolate(source, noise, sigma)
                state = coupling(source, state, source_noisy, noise, sigma)
            velocity = target_velocity(state, sigma).float()
            if stats is not None:
                stats.target_evaluations += 1

        state = (state.float() + config.eta * delta_sigma * velocity).to(source.dtype)
        if return_middle and step - first_step + 1 == middle_after:
            middle = state.clone()

    if return_middle:
        return state, state.clone() if middle is None else middle
    return state


def EchoEdit(
    source: Tensor,
    sigmas: Tensor,
    source_velocity: Velocity,
    target_velocity: Velocity,
    *,
    config: EditConfig = DEFAULT_EDIT_CONFIG,
    generator: torch.Generator | None = None,
    return_middle: bool = False,
    stats: EditStats | None = None,
) -> EditOutput:
    """Integrate the velocity difference using the translation coupling.

    ``sigmas`` is the descending noise schedule, including its clean endpoint.
    Each velocity function accepts a noisy latent and a scalar noise level.
    With ``return_middle``, also return the state after half the active updates,
    rounded up. During the optional refinement this state can be a noisy latent.
    """
    return _integrate(
        source,
        sigmas,
        source_velocity,
        target_velocity,
        _translation,
        config,
        generator,
        return_middle,
        stats,
    )


def EchoEditPlus(
    source: Tensor,
    sigmas: Tensor,
    source_velocity: Velocity,
    target_velocity: Velocity,
    *,
    config: EditConfig = DEFAULT_EDIT_CONFIG,
    generator: torch.Generator | None = None,
    return_middle: bool = False,
    stats: EditStats | None = None,
) -> EditOutput:
    """Integrate with the OT coupling: corrupt both clean latents with shared noise.

    Arguments and return values follow :func:`EchoEdit`.
    """
    return _integrate(
        source,
        sigmas,
        source_velocity,
        target_velocity,
        _shared_noise,
        config,
        generator,
        return_middle,
        stats,
    )
