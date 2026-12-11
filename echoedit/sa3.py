"""Stable Audio 3 conditioning, scheduling, and waveform conversion."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor

from .algorithms import (
    DEFAULT_EDIT_CONFIG,
    EchoEdit,
    EchoEditPlus,
    EditConfig,
    EditOutput,
    EditStats,
    Velocity,
)

if TYPE_CHECKING:
    from stable_audio_3.model import StableAudioModel

Conditioning = list[dict[str, str | float]]
Method = Literal["echoedit", "echoedit+"]
_METHODS = {"echoedit": EchoEdit, "echoedit+": EchoEditPlus}


@dataclass(frozen=True)
class StableAudio3Config:
    """Stable Audio 3 guidance and latent padding settings."""

    src_guidance_scale: float = 1.5
    tar_guidance_scale: float = 5.5
    duration_padding_sec: float = 6.0
    apg_scale: float = 1.0
    rescale_cfg: bool = True

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.duration_padding_sec)
            or self.duration_padding_sec < 0
        ):
            raise ValueError("duration_padding_sec must be finite and nonnegative")


_DEFAULT_SA3_CONFIG = StableAudio3Config()


class StableAudio3Editor:
    """Run either method with an externally installed Stable Audio 3 model."""

    def __init__(
        self,
        model: StableAudioModel,
        settings: StableAudio3Config = _DEFAULT_SA3_CONFIG,
    ) -> None:
        self.model = model
        self.settings = settings

    @property
    def device(self) -> torch.device:
        return torch.device(self.model.device)

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "medium",
        *,
        device: str | torch.device | None = None,
        model_half: bool | None = None,
        settings: StableAudio3Config = _DEFAULT_SA3_CONFIG,
    ) -> StableAudio3Editor:
        try:
            from stable_audio_3.model import StableAudioModel
        except ModuleNotFoundError as exc:
            if exc.name != "stable_audio_3":
                raise
            raise ImportError(
                "Install Stable Audio 3 as described in the README"
            ) from exc

        device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if model_half is None:
            model_half = device.type == "cuda"
        model = StableAudioModel.from_pretrained(
            model_name, device=str(device), model_half=model_half
        )
        model.model.eval()
        return cls(model, settings)

    def _velocity(
        self,
        conditioning: Conditioning,
        negative_conditioning: Conditioning | None,
        source: Tensor,
        padding_mask: Tensor | None,
        cfg_scale: float,
    ) -> Velocity:
        wrapper = self.model.model
        batch, _, length = source.shape
        mask = torch.zeros((batch, 1, length), device=source.device)
        masked_input = torch.zeros(source.shape, device=source.device)

        def encode(entries: Conditioning, *, negative: bool = False) -> dict:
            tensors = wrapper.conditioner(entries, source.device)
            tensors["inpaint_mask"] = [mask]
            tensors["inpaint_masked_input"] = [masked_input]
            return wrapper.get_conditioning_inputs(tensors, negative=negative)

        kwargs = encode(conditioning)
        if negative_conditioning is not None:
            kwargs.update(encode(negative_conditioning, negative=True))
        kwargs = {
            key: value.to(source.dtype) if isinstance(value, Tensor) else value
            for key, value in kwargs.items()
        }

        def predict(latent: Tensor, sigma: Tensor) -> Tensor:
            batch_sigma = sigma.to(latent.dtype).expand(latent.shape[0])
            return wrapper.model(
                latent,
                batch_sigma,
                cfg_scale=cfg_scale,
                batch_cfg=True,
                rescale_cfg=self.settings.rescale_cfg,
                padding_mask=padding_mask,
                apg_scale=self.settings.apg_scale,
                **kwargs,
            )

        return predict

    @torch.no_grad()
    def edit_latents(
        self,
        source: Tensor,
        source_conditioning: Conditioning,
        target_conditioning: Conditioning,
        *,
        method: Method = "echoedit+",
        config: EditConfig = DEFAULT_EDIT_CONFIG,
        negative_conditioning: Conditioning | None = None,
        dist_shift=None,
        generator: torch.Generator | None = None,
        return_middle: bool = False,
        stats: EditStats | None = None,
    ) -> EditOutput:
        """Edit ``[batch, channels, time]`` latents using the SA3 noise schedule."""
        from stable_audio_3.data.utils import (
            compute_effective_seq_len_from_conditioning,
            create_padding_mask_from_lengths,
        )
        from stable_audio_3.inference.sampling import build_schedule

        if method not in _METHODS:
            raise ValueError(
                f"Unknown method {method!r}; use 'echoedit' or 'echoedit+'"
            )
        wrapper = self.model.model
        source = source.to(
            device=self.device, dtype=next(wrapper.model.parameters()).dtype
        )
        batch, _, length = source.shape
        for entries in (
            source_conditioning,
            target_conditioning,
            negative_conditioning,
        ):
            if entries is not None and len(entries) != batch:
                raise ValueError(
                    "conditioning must contain one entry per source latent"
                )
        if config.active_steps == 0:
            return (source.clone(), source.clone()) if return_middle else source.clone()

        sample_rate = wrapper.sample_rate
        ratio = getattr(wrapper.pretransform, "downsampling_ratio", 1)
        effective_length = compute_effective_seq_len_from_conditioning(
            source_conditioning, sample_rate, ratio, source.device
        )
        padding_mask = None
        if effective_length is not None:
            headroom = int(self.settings.duration_padding_sec * sample_rate / ratio)
            valid_lengths = (effective_length + headroom).clamp(max=length).long()
            padding_mask = create_padding_mask_from_lengths(valid_lengths, length)

        sigmas = build_schedule(
            steps=config.steps,
            sigma_max=1.0,
            dist_shift=wrapper.sampling_dist_shift
            if dist_shift is None
            else dist_shift,
            effective_seq_len=effective_length,
            fallback_seq_len=length,
            include_endpoint=True,
            device=source.device,
        )
        if sigmas.ndim == 2:
            sigmas = sigmas.mean(dim=0)
        source_velocity = self._velocity(
            source_conditioning,
            negative_conditioning,
            source,
            padding_mask,
            self.settings.src_guidance_scale,
        )
        target_velocity = self._velocity(
            target_conditioning,
            negative_conditioning,
            source,
            padding_mask,
            self.settings.tar_guidance_scale,
        )
        return _METHODS[method](
            source,
            sigmas,
            source_velocity,
            target_velocity,
            config=config,
            generator=generator,
            return_middle=return_middle,
            stats=stats,
        )

    @torch.inference_mode()
    def edit_waveform(
        self,
        waveform: Tensor,
        sample_rate: int,
        source_prompt: str,
        target_prompt: str,
        *,
        method: Method = "echoedit+",
        config: EditConfig = DEFAULT_EDIT_CONFIG,
        negative_prompt: str | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, int]:
        """Edit one float waveform ``[channels, time]`` at its original duration."""
        if waveform.ndim != 2 or not waveform.numel() or sample_rate <= 0:
            raise ValueError(
                "expected nonempty [channels, time] audio and a positive sample rate"
            )
        duration = waveform.shape[-1] / sample_rate
        output_rate = self.model.model.sample_rate
        padding = self.settings.duration_padding_sec
        source_conditioning = [{"prompt": source_prompt, "seconds_total": duration}]
        target_conditioning = [{"prompt": target_prompt, "seconds_total": duration}]
        negative_conditioning = (
            [{"prompt": negative_prompt, "seconds_total": duration}]
            if negative_prompt
            else None
        )
        sample_size = self.model._adapt_sample_size(
            source_conditioning,
            sample_size=int((duration + padding + 4.0) * output_rate),
            duration_padding_sec=padding,
        )
        source, _ = self.model._encode_audio_input(
            (sample_rate, waveform), sample_size, inpaint_mask=None
        )
        edited = self.edit_latents(
            source,
            source_conditioning,
            target_conditioning,
            method=method,
            config=config,
            negative_conditioning=negative_conditioning,
            generator=generator,
        )
        autoencoder = self.model.model.pretransform
        decoded = autoencoder.decode(edited.to(next(autoencoder.parameters()).dtype))
        output = decoded[0, :, : int(duration * output_rate)].float().clamp(-1, 1)
        return output, output_rate
