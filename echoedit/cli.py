"""Run EchoEdit or EchoEdit+ on an audio file or dataset."""

import argparse
from itertools import islice
from pathlib import Path

import soundfile as sf
import torch

from .algorithms import EditConfig
from .datasets import CATEGORIES, iter_dataset
from .sa3 import StableAudio3Config, StableAudio3Editor


def _add_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--method", choices=("echoedit", "echoedit+"), default="echoedit+"
    )
    parser.add_argument(
        "--model", default="medium", help="Stable Audio 3 checkpoint name"
    )
    parser.add_argument("--device", help="Torch device (defaults to CUDA if available)")
    parser.add_argument(
        "--full-precision", action="store_true", help="Disable half precision"
    )
    parser.add_argument("--seed", type=int, default=42, help="Noise seed for each edit")
    parser.add_argument("--steps", type=int, default=28, help="Total schedule steps")
    parser.add_argument(
        "--n-max", type=int, help="Active steps (default: min(24, steps))"
    )
    parser.add_argument(
        "--n-min", type=int, default=0, help="Final target-only refinement steps"
    )
    parser.add_argument(
        "--n-avg", type=int, default=1, help="Noise pairs per editing step"
    )
    parser.add_argument(
        "--eta", type=float, default=1.0, help="Euler update multiplier"
    )
    parser.add_argument("--source-guidance", type=float, default=1.5)
    parser.add_argument("--target-guidance", type=float, default=5.5)
    parser.add_argument("--negative-prompt")
    parser.add_argument("--duration-padding-sec", type=float, default=6.0)
    parser.add_argument("--apg-scale", type=float, default=1.0)
    parser.add_argument("--no-rescale-cfg", action="store_true")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="echoedit", description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    single = subcommands.add_parser("edit", help="Edit one audio file")
    single.add_argument("--input", type=Path, required=True)
    single.add_argument("--source-prompt", required=True)
    single.add_argument("--target-prompt", required=True)
    single.add_argument("--output", type=Path, required=True, help="Output .wav path")
    _add_options(single)

    dataset = subcommands.add_parser("dataset", help="Run the benchmark metadata")
    dataset.add_argument("--dataset-dir", type=Path, default=Path("datasets"))
    dataset.add_argument("--output-dir", type=Path, default=Path("outputs"))
    dataset.add_argument("--category", choices=CATEGORIES)
    dataset.add_argument("--limit", type=int, help="Maximum number of records to edit")
    _add_options(dataset)

    args = parser.parse_args(argv)
    try:
        config = EditConfig(
            steps=args.steps,
            n_max=args.n_max,
            n_min=args.n_min,
            n_avg=args.n_avg,
            eta=args.eta,
        )
        settings = StableAudio3Config(
            src_guidance_scale=args.source_guidance,
            tar_guidance_scale=args.target_guidance,
            duration_padding_sec=args.duration_padding_sec,
            apg_scale=args.apg_scale,
            rescale_cfg=not args.no_rescale_cfg,
        )
        if args.command == "edit":
            if not args.input.is_file():
                raise FileNotFoundError(args.input)
            if args.output.suffix.lower() != ".wav":
                raise ValueError("--output must be a .wav file")
            jobs = [(args.input, args.source_prompt, args.target_prompt, args.output)]
        else:
            if args.limit is not None and args.limit < 1:
                raise ValueError("--limit must be positive")
            records = iter_dataset(args.dataset_dir, args.category)
            jobs = [
                (
                    record.audio_path,
                    record.source_prompt,
                    record.target_prompt,
                    args.output_dir
                    / args.method
                    / record.category
                    / f"{record.uid}.wav",
                )
                for record in islice(records, args.limit)
            ]
            if not jobs:
                raise ValueError("No dataset records selected")
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    editor = StableAudio3Editor.from_pretrained(
        args.model,
        device=args.device,
        model_half=False if args.full_precision else None,
        settings=settings,
    )
    for audio_path, source_prompt, target_prompt, output_path in jobs:
        audio, rate = sf.read(audio_path, dtype="float32", always_2d=True)
        generator = torch.Generator(device=editor.device).manual_seed(args.seed)
        edited, output_rate = editor.edit_waveform(
            torch.from_numpy(audio.T.copy()),
            rate,
            source_prompt,
            target_prompt,
            method=args.method,
            config=config,
            negative_prompt=args.negative_prompt,
            generator=generator,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(output_path, edited.cpu().T.numpy(), output_rate)
        print(f"{audio_path} -> {output_path}", flush=True)
