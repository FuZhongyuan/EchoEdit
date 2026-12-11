"""Read source/target prompt pairs from the benchmark metadata."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

CATEGORIES = ("add", "del", "rep")


@dataclass(frozen=True)
class DatasetEdit:
    category: str
    uid: str
    audio_path: Path
    source_prompt: str
    target_prompt: str


def iter_dataset(root: Path, category: str | None = None) -> Iterator[DatasetEdit]:
    """Yield the requested edits in metadata order (add, delete, replace)."""
    if category is not None and category not in CATEGORIES:
        raise ValueError(f"Unknown dataset category: {category!r}")
    for operation in (category,) if category else CATEGORIES:
        metadata = root / f"{operation}_meta.json"
        records = json.loads(metadata.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise TypeError(f"{metadata}: expected a JSON list")
        for index, record in enumerate(records, start=1):
            try:
                uid = record["Uid"]
                source_prompt = record["Original_prompt"]
                target_prompt = record["Target_prompt"]
            except (KeyError, TypeError) as exc:
                raise ValueError(f"{metadata}: incomplete record {index}") from exc
            if (
                not isinstance(uid, str)
                or uid in ("", ".", "..")
                or "/" in uid
                or "\\" in uid
            ):
                raise ValueError(f"{metadata}: invalid Uid in record {index}")
            if not all(
                isinstance(prompt, str) for prompt in (source_prompt, target_prompt)
            ):
                raise ValueError(f"{metadata}: expected text prompts in record {index}")
            audio_path = root / "audios" / operation / f"{uid}.wav"
            if not audio_path.is_file():
                raise FileNotFoundError(audio_path)
            yield DatasetEdit(operation, uid, audio_path, source_prompt, target_prompt)
