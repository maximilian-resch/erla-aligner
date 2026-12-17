# ERLA-Aligner

**ERLA** stands for **Ensemble-refined Learned Alignment**. ERLA-Aligner
combines **BAS MAUS**, **Montreal Forced Aligner (MFA)**, and **WhisperX** to
produce German word and phoneme alignments.
It fuses the aligner outputs and applies a
bundled, trained Random Forest model to refine phoneme onset times. The
command-line tool accepts an audio file and its transcript, then writes a
TextGrid and review reports.

## Requirements

- Python 3.11–3.13
- Internet access for the BAS MAUS web service
- Internet access on first use of WhisperX to download its models and NLTK data
- A local MFA installation, German dictionary, acoustic model, and G2P model
- The [package's WhisperX fork](https://github.com/maximilian-resch/whisperX) and its runtime dependencies
- The `ffmpeg` and `espeak-ng` system packages for WhisperX

The trained Random Forest model and its compact inference metadata are included
in the package. You do not need to provide or train the model to run inference.

## Installation

Install the package from PyPI:

```bash
python -m pip install erla-aligner
```

On Linux, pip may select a CUDA-enabled PyTorch build through WhisperX. If you
want CPU-only PyTorch, install the matching CPU builds first, then install the
package with the CPU index available during dependency resolution:

```bash
python -m pip install --no-cache-dir \
  --index-url https://pypi.org/simple/ \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  torch==2.8.0+cpu torchaudio==2.8.0+cpu torchvision==0.23.0+cpu

python -m pip install --no-cache-dir \
  --index-url https://pypi.org/simple/ \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  erla-aligner
```

WhisperX downloads the NLTK `punkt_tab` sentence-tokenizer data automatically
on first use. If NLTK refuses to write to its default data directory because of
permissions, use a private directory:

```bash
export NLTK_DATA="$HOME/.local/share/nltk_data"
mkdir -p "$NLTK_DATA"
chmod 700 "$NLTK_DATA"
python -m nltk.downloader -d "$NLTK_DATA" punkt_tab
```

Keep `NLTK_DATA` set when running the tool so NLTK can find the downloaded
resource.

## Configure MFA

MFA is run through `conda run`; the configured Conda environment must contain
the `mfa` command. The dictionary, acoustic model, and G2P model must already be
installed locally.

The package includes YAML configuration files under
`src/erla/resources/config/` in a source checkout. MFA
settings can be kept in one user-owned file, outside the virtual environment.
Copy the bundled `mfa.yaml` from the installed package:

```bash
MFA_DEFAULT="$(python -c 'from pathlib import Path; import erla as p; print(Path(p.__file__).parent / "resources" / "config" / "mfa.yaml")')"
mkdir -p "$HOME/.config/phoneme-aligner"
cp "$MFA_DEFAULT" "$HOME/.config/phoneme-aligner/mfa.yaml"
```

Edit `~/.config/phoneme-aligner/mfa.yaml` with your MFA environment and
absolute paths to the dictionary and models:

```yaml
mfa:
  conda_env: "your-mfa-conda-environment"
  dictionary: "/path/to/german_mfa.dict"
  acoustic_model: "/path/to/german_mfa.zip"
  g2p_model: "/path/to/german_g2p.zip"
```

Tell the package to use this MFA-specific file:

```bash
export PHONEME_ALIGNER_MFA_CONFIG="$HOME/.config/phoneme-aligner/mfa.yaml"
```

This setting only overrides MFA configuration; the package continues loading
its other configuration files from the bundled defaults. If unset, it uses the
bundled `mfa.yaml`. The older `PHONEME_ALIGNER_CONFIG_DIR` setting still
redirects the entire configuration directory.

## Install WhisperX system dependencies

WhisperX uses `ffmpeg` to load audio. The phonemizer backend used by this
project also requires the `espeak-ng` system library. On Debian or Ubuntu,
install them with:

```bash
sudo apt install ffmpeg espeak-ng
```

On other operating systems, install the equivalent `ffmpeg` and `espeak-ng`
packages using the platform's package manager.

## Run the command-line tool

The audio file must be inside a directory named `audio`. The directory
immediately above `audio` is used as the dataset name when storing aligner
caches. For example:

```text
data/
└── my_dataset/
    ├── audio/
    │   └── example.wav
    └── transcripts/
        └── example.txt
```

After installation, align an audio/transcript pair with:

```bash
erla \
  data/my_dataset/audio/example.wav \
  data/my_dataset/transcripts/example.txt
```

Or invoke the module directly:

```bash
python -m erla.pipeline \
  data/my_dataset/audio/example.wav \
  data/my_dataset/transcripts/example.txt
```

Both positional arguments are required. The transcript should be plain text.
Use `--help` to see all options:

```bash
erla --help
```

By default, the tool names the output files after the input audio file (using
its filename without the extension) and writes them under `results/`, relative
to the current working directory. For `example.wav`, it creates:

- `results/example.TextGrid` — refined phoneme alignment
- `results/example_review.csv` — review candidates in CSV format
- `results/example_review.json` — review candidates in JSON format

Choose different output paths with `--textgrid`, `--review-csv`, and
`--review-json`.

The `--rf-model` and `--model-metadata` options can select alternative model
artifacts. The bundled model and metadata are used by default.

## Use inference from Python

The same inference flow is available as a Python API. It writes the TextGrid
and review files and returns the review candidates as a pandas DataFrame:

```python
from pathlib import Path

from erla.pipeline.orchestrator import PipelineOrchestrator

pipeline = PipelineOrchestrator()
review = pipeline.run_inference(
    audio_path=Path("data/my_dataset/audio/erld4580.wav"),
    transcript_path=Path("data/my_dataset/transcripts/erld4580.txt"),
    output_textgrid=Path("results/alignment.TextGrid"),
    review_csv=Path("results/review.csv"),
    review_json=Path("results/review.json"),
)
```

`audio_path`, `transcript_path`, `output_textgrid`, and `review_csv` are
required. `review_json` is optional. The bundled Random Forest model and
metadata are used by default; optional `rf_model_path` and
`model_metadata_path` arguments can point to alternative artifacts. The API
uses the same aligners and configuration as the CLI.

## How inference works

For each input pair, the tool runs MAUS, MFA, and WhisperX, combines their
alignments, extracts the trained feature set, and applies the bundled Random
Forest to refine onset times. It then exports a TextGrid and flags uncertain
phonemes for human review. Review candidates are suggestions for inspection,
not replacements for checking the alignment.

The review-list functionality is experimental and still needs improvement.
Do not rely on its suggestions without manually checking the corresponding
alignments.

Aligner outputs are cached under `data/cache/` and processed files are written
under `data/processed/`, relative to the current working directory. Delete the
relevant cache files if you want to force an aligner to run again after changing
its settings.

## License and acknowledgements

This project is distributed under the MIT License. WhisperX is a modified
upstream dependency; retain and consult the WhisperX license and copyright
notices when redistributing the fork.

The bundled trained model was trained using the BASPD1 dataset from LMU
Munich. Dataset credit: [BASPD1 — Bavarian Archive for Speech Signals
(BAS)](https://www.phonetik.uni-muenchen.de/Bas/BasPD1eng.html).
