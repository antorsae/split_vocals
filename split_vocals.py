#!/usr/bin/env python3
"""
Split lead vocals from a stereo song using SAM-Audio.

Usage:
    python split_vocals.py -i song.flac
    python split_vocals.py -i song.wav --candidates 16
    python split_vocals.py -i song.mp3 --stereo-mode spectral
"""

import argparse
import logging
from enum import Enum
from pathlib import Path
from typing import Callable

import torch
import torchaudio

from sam_audio import SAMAudio, SAMAudioProcessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".wav", ".flac", ".mp3"}
MODEL_SAMPLE_RATE = 48000


class StereoMode(str, Enum):
    """
    Stereo processing modes, ranked by expected quality (best first):

    1. SPECTRAL  - Best: Uses mono separation as a spectral mask on original stereo.
                   Preserves original stereo field most accurately.

    2. MID_SIDE  - Great: Processes Mid (L+R) and Side (L-R) separately.
                   Excellent for center-panned vocals (typical in pop/rock).

    3. SEPARATE  - Good: Processes L and R channels independently.
                   Preserves stereo but may have subtle phase differences.

    4. MONO      - Basic: Mixes to mono, duplicates output to stereo.
                   Loses all stereo information. Fastest (1 inference).
    """
    SPECTRAL = "spectral"
    MID_SIDE = "mid-side"
    SEPARATE = "separate"
    MONO = "mono"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split lead vocals from a song using SAM-Audio",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Stereo modes (ranked by expected quality):
  spectral  - Best: Spectral masking preserves original stereo field
  mid-side  - Great: Mid-Side processing, ideal for center-panned vocals
  separate  - Good: Process L/R channels independently
  mono      - Basic: Mix to mono, duplicate to stereo (fastest)
        """,
    )
    parser.add_argument(
        "-i", "--input",
        type=Path,
        required=True,
        help="Input audio file (wav, flac, or mp3)",
    )
    parser.add_argument(
        "-o", "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to input file directory)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="facebook/sam-audio-large",
        help="Model checkpoint to use (default: facebook/sam-audio-large)",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=8,
        help="Number of reranking candidates (higher = better quality, slower)",
    )
    parser.add_argument(
        "--stereo-mode",
        type=StereoMode,
        choices=list(StereoMode),
        default=StereoMode.SPECTRAL,
        help="Stereo processing mode (default: spectral)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run inference on",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["float32", "float16", "bfloat16"],
        default="float16",
        help="Model precision (default: float16 for lower VRAM)",
    )
    parser.add_argument(
        "--keep-original-sample-rate",
        action="store_true",
        help="Resample output to original sample rate (default: output at 48kHz)",
    )
    parser.add_argument(
        "--description",
        type=str,
        default="Lead vocals, singing voice",
        help="Description of the sound to extract",
    )
    return parser.parse_args()


def load_audio(path: Path) -> tuple[torch.Tensor, int]:
    """Load audio file and return waveform and sample rate."""
    logger.info(f"Loading audio: {path}")
    waveform, sample_rate = torchaudio.load(path)
    logger.info(
        f"Loaded: {waveform.shape[0]} channels, {sample_rate} Hz, "
        f"{waveform.shape[1] / sample_rate:.2f} seconds"
    )
    return waveform, sample_rate


def resample(waveform: torch.Tensor, from_sr: int, to_sr: int) -> torch.Tensor:
    """Resample audio if sample rates differ."""
    if from_sr != to_sr:
        waveform = torchaudio.functional.resample(waveform, from_sr, to_sr)
    return waveform


def to_stereo(audio: torch.Tensor) -> torch.Tensor:
    """Ensure audio is stereo (2, T)."""
    if audio.dim() == 1:
        audio = audio.unsqueeze(0)
    if audio.shape[0] == 1:
        return audio.repeat(2, 1)
    return audio


def save_audio(
    waveform: torch.Tensor,
    path: Path,
    sample_rate: int,
    original_extension: str,
) -> None:
    """Save audio in the specified format with high quality settings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = original_extension.lower()

    if ext == ".flac":
        torchaudio.save(str(path), waveform, sample_rate, format="flac", bits_per_sample=24)
    elif ext == ".wav":
        torchaudio.save(str(path), waveform, sample_rate, format="wav", encoding="PCM_S", bits_per_sample=24)
    elif ext == ".mp3":
        torchaudio.save(str(path), waveform, sample_rate, format="mp3", compression=320)
    else:
        raise ValueError(f"Unsupported format: {ext}")

    logger.info(f"Saved: {path}")


class VocalSeparator:
    """Handles vocal separation with different stereo processing modes."""

    def __init__(
        self,
        model: SAMAudio,
        processor: SAMAudioProcessor,
        device: str,
        description: str,
        candidates: int,
    ):
        self.model = model
        self.processor = processor
        self.device = device
        self.description = description
        self.candidates = candidates

    def separate_mono(self, mono: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Separate a mono audio tensor.

        Args:
            mono: (1, T) or (T,) tensor at MODEL_SAMPLE_RATE

        Returns:
            (vocals, residual) each as (T,) tensors
        """
        if mono.dim() == 1:
            mono = mono.unsqueeze(0)

        batch = self.processor(
            audios=[mono],
            descriptions=[self.description],
        ).to(self.device)

        with torch.inference_mode():
            result = self.model.separate(
                batch,
                predict_spans=True,
                reranking_candidates=self.candidates,
            )

        vocals = result.target[0].cpu()
        residual = result.residual[0].cpu()
        return vocals, residual

    def process_mono_mode(self, stereo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Mode: MONO
        Mix to mono, separate, duplicate to stereo.
        Quality: Basic - loses stereo information.
        Inferences: 1
        """
        logger.info("Stereo mode: MONO (mix to mono, duplicate output)")
        mono = stereo.mean(dim=0)
        vocals, residual = self.separate_mono(mono)
        return to_stereo(vocals.unsqueeze(0)), to_stereo(residual.unsqueeze(0))

    def process_separate_mode(self, stereo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Mode: SEPARATE
        Process left and right channels independently.
        Quality: Good - preserves stereo but may have phase differences.
        Inferences: 2
        """
        logger.info("Stereo mode: SEPARATE (process L/R independently)")

        left, right = stereo[0], stereo[1]

        logger.info("Processing left channel...")
        vocals_l, residual_l = self.separate_mono(left)

        logger.info("Processing right channel...")
        vocals_r, residual_r = self.separate_mono(right)

        vocals = torch.stack([vocals_l, vocals_r], dim=0)
        residual = torch.stack([residual_l, residual_r], dim=0)
        return vocals, residual

    def process_mid_side_mode(self, stereo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Mode: MID_SIDE
        Convert to Mid-Side, separate each, convert back.
        Quality: Great - excellent for center-panned vocals.
        Inferences: 2
        """
        logger.info("Stereo mode: MID-SIDE (process Mid and Side separately)")

        left, right = stereo[0], stereo[1]

        # Encode to Mid-Side
        mid = (left + right) / 2.0   # Center content
        side = (left - right) / 2.0  # Stereo difference

        logger.info("Processing Mid channel (center content)...")
        vocals_mid, residual_mid = self.separate_mono(mid)

        logger.info("Processing Side channel (stereo difference)...")
        vocals_side, residual_side = self.separate_mono(side)

        # Decode back to L/R
        vocals_l = vocals_mid + vocals_side
        vocals_r = vocals_mid - vocals_side
        residual_l = residual_mid + residual_side
        residual_r = residual_mid - residual_side

        vocals = torch.stack([vocals_l, vocals_r], dim=0)
        residual = torch.stack([residual_l, residual_r], dim=0)
        return vocals, residual

    def process_spectral_mode(self, stereo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Mode: SPECTRAL
        Use mono separation to create a soft mask, apply to original stereo.
        Quality: Best - preserves original stereo field most accurately.
        Inferences: 1
        """
        logger.info("Stereo mode: SPECTRAL (spectral masking on original stereo)")

        # STFT parameters for high quality
        n_fft = 4096
        hop_length = 1024
        window = torch.hann_window(n_fft, device=stereo.device)

        # Get mono separation
        mono = stereo.mean(dim=0)
        vocals_mono, residual_mono = self.separate_mono(mono)

        # Ensure same length
        min_len = min(stereo.shape[1], vocals_mono.shape[0], residual_mono.shape[0])
        stereo = stereo[:, :min_len]
        vocals_mono = vocals_mono[:min_len]
        residual_mono = residual_mono[:min_len]

        # Compute STFTs
        mix_mono_stft = torch.stft(
            mono[:min_len], n_fft=n_fft, hop_length=hop_length,
            window=window, return_complex=True
        )
        vocals_mono_stft = torch.stft(
            vocals_mono, n_fft=n_fft, hop_length=hop_length,
            window=window, return_complex=True
        )
        residual_mono_stft = torch.stft(
            residual_mono, n_fft=n_fft, hop_length=hop_length,
            window=window, return_complex=True
        )

        # Compute soft masks using Wiener-like filtering
        eps = 1e-8
        mix_mag = mix_mono_stft.abs() + eps
        vocals_mag = vocals_mono_stft.abs()
        residual_mag = residual_mono_stft.abs()

        # Soft masks based on magnitude ratios
        vocals_mask = vocals_mag / (vocals_mag + residual_mag + eps)
        residual_mask = residual_mag / (vocals_mag + residual_mag + eps)

        # Apply masks to original stereo channels
        vocals_stereo = []
        residual_stereo = []

        for ch in range(2):
            ch_stft = torch.stft(
                stereo[ch], n_fft=n_fft, hop_length=hop_length,
                window=window, return_complex=True
            )

            # Apply masks
            vocals_ch_stft = ch_stft * vocals_mask
            residual_ch_stft = ch_stft * residual_mask

            # Inverse STFT
            vocals_ch = torch.istft(
                vocals_ch_stft, n_fft=n_fft, hop_length=hop_length,
                window=window, length=min_len
            )
            residual_ch = torch.istft(
                residual_ch_stft, n_fft=n_fft, hop_length=hop_length,
                window=window, length=min_len
            )

            vocals_stereo.append(vocals_ch)
            residual_stereo.append(residual_ch)

        vocals = torch.stack(vocals_stereo, dim=0)
        residual = torch.stack(residual_stereo, dim=0)
        return vocals, residual

    def separate(
        self,
        waveform: torch.Tensor,
        mode: StereoMode,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Separate vocals from audio using the specified stereo mode.

        Args:
            waveform: (C, T) tensor at MODEL_SAMPLE_RATE
            mode: Stereo processing mode

        Returns:
            (vocals, residual) each as (C, T) tensors
        """
        is_stereo = waveform.shape[0] == 2

        if not is_stereo:
            # Mono input - just process directly
            logger.info("Input is mono, processing directly")
            mono = waveform[0] if waveform.dim() == 2 else waveform
            vocals, residual = self.separate_mono(mono)
            return vocals.unsqueeze(0), residual.unsqueeze(0)

        # Stereo input - use selected mode
        mode_handlers: dict[StereoMode, Callable] = {
            StereoMode.MONO: self.process_mono_mode,
            StereoMode.SEPARATE: self.process_separate_mode,
            StereoMode.MID_SIDE: self.process_mid_side_mode,
            StereoMode.SPECTRAL: self.process_spectral_mode,
        }

        handler = mode_handlers[mode]
        return handler(waveform)


def main() -> None:
    args = parse_args()

    # Validate input file
    input_path = args.input.resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    ext = input_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported format: {ext}. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    # Set output directory
    output_dir = args.output_dir or input_path.parent
    output_dir = output_dir.resolve()

    # Generate output filenames
    stem = input_path.stem
    vocals_path = output_dir / f"{stem}-vocals{ext}"
    novocals_path = output_dir / f"{stem}-novocals{ext}"

    # Load audio
    waveform, original_sr = load_audio(input_path)

    # Resample to model's sample rate
    waveform_48k = resample(waveform, original_sr, MODEL_SAMPLE_RATE)

    # Load model and processor
    logger.info(f"Loading model: {args.model}")
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map[args.dtype]
    model = SAMAudio.from_pretrained(args.model)
    processor = SAMAudioProcessor.from_pretrained(args.model)
    model = model.eval().to(device=args.device, dtype=dtype)
    logger.info(f"Model loaded on {args.device} with dtype {args.dtype}")

    # Create separator
    separator = VocalSeparator(
        model=model,
        processor=processor,
        device=args.device,
        description=args.description,
        candidates=args.candidates,
    )

    # Separate
    logger.info(f"Processing with description: '{args.description}'")
    logger.info(f"Using {args.candidates} reranking candidates")

    vocals, residual = separator.separate(waveform_48k, args.stereo_mode)

    # Determine output sample rate
    if args.keep_original_sample_rate:
        output_sr = original_sr
        vocals = resample(vocals, MODEL_SAMPLE_RATE, output_sr)
        residual = resample(residual, MODEL_SAMPLE_RATE, output_sr)
        logger.info(f"Output sample rate: {output_sr} Hz (original)")
    else:
        output_sr = MODEL_SAMPLE_RATE
        logger.info(f"Output sample rate: {output_sr} Hz (native)")

    # Save outputs
    save_audio(vocals, vocals_path, output_sr, ext)
    save_audio(residual, novocals_path, output_sr, ext)

    logger.info("Done!")


if __name__ == "__main__":
    main()
