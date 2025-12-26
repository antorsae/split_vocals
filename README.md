# split_vocals

Split lead vocals from stereo songs using [SAM-Audio](https://github.com/facebookresearch/sam-audio).

## Requirements

- Python 3.10+
- CUDA GPU: 12GB+ VRAM (float16) or 48GB+ (float32 with 60s chunks)
- FFmpeg (system-level)

```bash
# Arch Linux
sudo pacman -S ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg
```

## Installation

```bash
# Install from GitHub
pip install git+https://github.com/antorsae/split_vocals.git

# Authenticate with HuggingFace (required for model weights)
hf auth login
```

Or clone and install locally:

```bash
git clone https://github.com/antorsae/split_vocals.git
cd split_vocals
pip install .
```

### Local Development (editable)

```bash
git submodule update --init --recursive
python -m venv .venv
.venv/bin/pip install -e vendor/sam-audio
.venv/bin/pip install -e .
```

## Usage

```bash
# After pip install, use the split-vocals command:
split-vocals -i song.flac

# Or run directly:
python split_vocals.py -i song.flac

# Outputs: song-vocals.flac, song-novocals.flac
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `-i, --input` | required | Input file (wav/flac/mp3) |
| `-o, --output-dir` | input dir | Output directory |
| `--model` | `facebook/sam-audio-large` | Model to use |
| `--candidates` | 8 | Reranking candidates (higher = better, slower) |
| `--candidate-batch-size` | auto | Process candidates in smaller batches to reduce VRAM |
| `--ranker-batch-size` | auto | Batch size for reranking to reduce VRAM on ranker device |
| `--stereo-mode` | `spectral` | Stereo processing mode |
| `--keep-original-sample-rate` | false | Output at original sample rate |
| `--device` | `cuda` | Device (cuda/cuda:N/cpu) |
| `--decoder-device` | none | Optional device for DACVAE decoder (e.g., cuda:1) |
| `--ranker-device` | none | Optional device for rerankers (e.g., cuda:2) |
| `--text-encoder-device` | ranker | Optional device for text encoder |
| `--vision-encoder-device` | ranker | Optional device for vision encoder |
| `--dtype` | `float16` | Model precision (float16/bfloat16/float32) |
| `--description` | "Lead vocals, singing voice" | Sound to extract |
| `--mask-power` | 1.0 | Spectral mask exponent (higher = harder mask) |
| `--mask-floor` | 0.0 | Spectral mask floor to reduce warble |
| `--vocals-highpass-hz` | 0 | High-pass vocals stem (Hz) |
| `--vocals-gate-db` | 0 | Gate vocals below this dB relative to peak |
| `--max-seconds` | 0 | Process only the first N seconds |
| `--chunk-seconds` | 60 | Process in N-second chunks (0 = disabled) |
| `--overlap-seconds` | 2 | Overlap between chunks for crossfade |

### Stereo Modes (ranked by quality)

| Mode | Inferences | Description |
|------|------------|-------------|
| `spectral` | 1 | **Best** - Wiener-like spectral masking, preserves true stereo field |
| `mid-side` | 2 | **Great** - M/S processing, ideal for center-panned vocals |
| `separate` | 2 | **Good** - Process L/R independently |
| `mono` | 1 | **Basic** - Mix to mono, duplicate output (fastest) |

### Multi-GPU Offload

If you have multiple GPUs, you can keep the main model on one device and offload
the DACVAE decoder and/or rankers to others:

```bash
python split_vocals.py -i song.flac \
  --device cuda:0 \
  --decoder-device cuda:1 \
  --ranker-device cuda:2
```

When you have 3+ GPUs and no explicit device overrides, the script auto-offloads
the decoder to `cuda:1` and the rankers to `cuda:2`.

### Spectral Mask Tuning

For spectral mode, you can trade off warble vs. isolation:

- `--mask-power` > 1 makes the mask harder (more isolation, more artifacts).
- `--mask-floor` > 0 softens gating (less warble, more bleed).
- `--vocals-highpass-hz` removes low-frequency rumble from vocals only.
- `--vocals-gate-db` silences low-energy regions (helps quiet sections).

### Examples

```bash
# Max quality
python split_vocals.py -i song.flac --candidates 16

# Use specific GPU
CUDA_VISIBLE_DEVICES=1 python split_vocals.py -i song.flac

# Mid-side stereo processing
python split_vocals.py -i song.wav --stereo-mode mid-side

# Keep original 96kHz sample rate
python split_vocals.py -i song.flac --keep-original-sample-rate

# Custom vocal description
python split_vocals.py -i song.mp3 --description "Female singing voice"

# Male solo voice prompt
python split_vocals.py -i song.flac --description "single male vocal, solo voice"

# Full precision (requires 48GB+ VRAM)
python split_vocals.py -i song.flac --dtype float32

# Long audio with smaller chunks (lower VRAM usage)
python split_vocals.py -i long_song.flac --chunk-seconds 30

# Test only the first 60 seconds
python split_vocals.py -i song.flac --max-seconds 60

# Spectral mask tuning + gate
python split_vocals.py -i song.flac \
  --mask-power 2.0 \
  --mask-floor 0.0 \
  --vocals-highpass-hz 50 \
  --vocals-gate-db -40
```

## License

MIT
