# EchoEdit: Stabilizing Inversion-Free Audio Editing via Optimal Transport Geometry

[![arXiv](https://img.shields.io/badge/Paper-arXiv-red.svg)](https://arxiv.org/abs/2606.15149)
[![Demo Page](https://img.shields.io/badge/Demo-Page-blue.svg)](https://fuzhongyuan.github.io/EchoEditDemoPage/)

This repository implements **EchoEdit** and **EchoEdit+** on Stable Audio 3.
Both methods edit an existing audio clip using a source description and a target
description, without training or source inversion.

## Install

Run the commands from this directory. Use Python 3.10+ and install a matching
PyTorch and torchaudio 2.7.1 build for your platform and CUDA version. Install
the external Stable Audio 3 backend at the pinned revision:

```bash
python -m pip install .
python -m pip install 'stable-audio-3 @ git+https://github.com/Stability-AI/stable-audio-3.git@4007b6f2987bcb760626c2b4ae3e3541753984e9'
```

Stable Audio 3 Medium requires Flash Attention 2; follow the installation
instructions in the upstream Stable Audio 3 README. Model weights are loaded
through Hugging Face on first use. If your checkpoint requires access approval,
accept its terms and authenticate locally with `hf auth login`. Model source,
weights, and audio datasets are not included in the Python package.

## Edit an audio file

```bash
echoedit edit --method echoedit+ \
  --input source.wav --output outputs/edited.wav \
  --source-prompt 'Rain falling on a rooftop.' \
  --target-prompt 'Rain falling on a rooftop with distant thunder.'
```

Use `--method echoedit` for **EchoEdit**. You can also run the CLI as
`python -m echoedit`. By default, the editor uses the `medium` checkpoint, selects
CUDA when available, and saves audio at the model's sample rate.

## Recommended step counts

The number of editing steps should be chosen according to the type of audio:

- **Sound effects and music**: use `--steps 28`. The longer schedule gives the
  edit more room to converge on complex timbral and musical changes.
- **Real-world audio editing** (e.g. field recordings, speech-in-scene, or
  natural ambience): use `--steps 8`. Shorter schedules are more robust for
  real recordings, where aggressive editing can introduce artifacts.

For example:

```bash
# Sound effects / music
echoedit edit --method echoedit+ --steps 28 --n-max 24 \
  --input source.wav --output outputs/edited.wav \
  --source-prompt 'Rain falling on a rooftop.' \
  --target-prompt 'Rain falling on a rooftop with distant thunder.'

# Real-world audio
echoedit edit --method echoedit+ --steps 8 --n-max 6 \
  --input source.wav --output outputs/edited.wav \
  --source-prompt 'Rain falling on a rooftop.' \
  --target-prompt 'Rain falling on a rooftop with distant thunder.'
```

## Run the dataset

The dataset runner reads `datasets/` by default, relative to the working directory.
It uses `Uid`, `Original_prompt`, and `Target_prompt` from each metadata record:

```text
datasets/
  add_meta.json
  del_meta.json
  rep_meta.json
  audios/{add,del,rep}/<Uid>.wav
```

To run matched settings for both methods on the full sound-effects benchmark:

```bash
for method in echoedit echoedit+; do
  echoedit dataset --method "$method" --steps 8 --n-max 6 \
    --target-guidance 4.5 --duration-padding-sec 4 --seed 42
done
```

Add `--category add --limit 1` for a smoke run. Files are written to
`outputs/<method>/<category>/<Uid>.wav`; repeated runs overwrite those files.
Use `--dataset-dir` or `--output-dir` to change the roots. Keep dataset files
local unless the upstream data licenses permit redistribution.

## Algorithms and Python API

At noise level `t`, both methods form the noisy source
`z_src = (1 - t) * x_src + t * noise`. Given the current edit `y`:

| Method | Target-side state |
| --- | --- |
| EchoEdit (`EchoEdit`) | `y + z_src - x_src` (translation coupling) |
| EchoEdit+ (`EchoEditPlus`) | `(1 - t) * y + t * noise` (shared-noise optimal-transport coupling) |

Both average `n_avg` paired target-minus-source velocity predictions per editing
step and apply an Euler update scaled by `eta`. Of the `steps` schedule intervals,
only the last `n_max` are used. If `n_min > 0`, the final `n_min` intervals use
target-only refinement, initialized once using the method's own coupling.
`n_max=0` skips editing (waveform output is then an autoencoder reconstruction).

- `echoedit/algorithms.py`: model-independent latent algorithms. Supply a
  descending noise schedule and source/target velocity callables. You can also
  request a midpoint latent, collect velocity-call counts, or supply a seeded
  `torch.Generator`.
- `echoedit/sa3.py`: `StableAudio3Editor` prepares the Stable Audio 3 schedule,
  conditioning, guidance, and padding mask. `edit_latents` exposes the SA3
  latent API; `edit_waveform` handles encoding and decoding.
- `echoedit/datasets.py` and `echoedit/cli.py`: dataset loading and inference CLI.

```python
from echoedit import EditConfig, StableAudio3Editor

editor = StableAudio3Editor.from_pretrained("medium", device="cuda")
# waveform is a float torch.Tensor of shape [channels, samples].
edited, output_rate = editor.edit_waveform(
    waveform,
    sample_rate,
    source_prompt,
    target_prompt,
    method="echoedit+",
    config=EditConfig(steps=28, n_max=24),
)
```

## Test and license

Run `python -m pip install '.[test]'` and `python -m pytest` for tests that
do not require checkpoint downloads or a GPU. See `LICENSE` for the code license.
The model, weights, and datasets are subject to their own terms.

## Note

 This codebase is still being organized. Some parts may be incomplete or subject to change.

## Test and license

If you find **EchoEdit** and **EchoEdit+** useful, please cite:

```bibtex

@article{fu2026echoedit,
  title={EchoEdit: Stabilizing Inversion-Free Audio Editing via Optimal Transport Geometry},
  author={Fu, Z and Jia, Y and Wang, H and Chen, P and Gao, J and Liu, C and Zeng, W and Chen, Y and Qin, Y},
  journal={arXiv preprint arXiv:2606.15149},
  year={2026},
  url={https://arxiv.org/abs/2606.15149}
}

@misc{jia2025automaticevaluationhighqualitypseudoparallel,
      title={Towards Automatic Evaluation and High-Quality Pseudo-Parallel Dataset Construction for Audio Editing: A Human-in-the-Loop Method}, 
      author={Yuhang Jia and Hui Wang and Xin Nie and Yujie Guo and Lianru Gao and Yong Qin},
      year={2025},
      eprint={2508.11966},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2508.11966}, 
}

```