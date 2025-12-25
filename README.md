# split_vocals

Split lead vocals from stereo songs using [SAM-Audio](https://github.com/facebookresearch/sam-audio).

## Requirements

- Python 3.10+
- CUDA GPU with 12GB+ VRAM (float16, default) or 48GB+ (float32)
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
| `--stereo-mode` | `spectral` | Stereo processing mode |
| `--keep-original-sample-rate` | false | Output at original sample rate |
| `--device` | `cuda` | Device (cuda/cuda:N/cpu) |
| `--dtype` | `float16` | Model precision (float16/bfloat16/float32) |
| `--description` | "Lead vocals, singing voice" | Sound to extract |

### Stereo Modes (ranked by quality)

| Mode | Inferences | Description |
|------|------------|-------------|
| `spectral` | 1 | **Best** - Wiener-like spectral masking, preserves true stereo field |
| `mid-side` | 2 | **Great** - M/S processing, ideal for center-panned vocals |
| `separate` | 2 | **Good** - Process L/R independently |
| `mono` | 1 | **Basic** - Mix to mono, duplicate output (fastest) |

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

# Full precision (requires 48GB+ VRAM)
python split_vocals.py -i song.flac --dtype float32
```

## License

MIT
