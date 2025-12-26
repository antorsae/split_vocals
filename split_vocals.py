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
import torch.nn.functional as F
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
        "--candidate-batch-size",
        type=int,
        default=None,
        help="Process reranking candidates in smaller batches to reduce VRAM",
    )
    parser.add_argument(
        "--ranker-batch-size",
        type=int,
        default=None,
        help="Batch size for reranking to reduce VRAM on ranker device",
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
        "--decoder-device",
        type=str,
        default=None,
        help="Optional device for DACVAE decoder (e.g., cuda:1)",
    )
    parser.add_argument(
        "--ranker-device",
        type=str,
        default=None,
        help="Optional device for rerankers (e.g., cuda:2)",
    )
    parser.add_argument(
        "--text-encoder-device",
        type=str,
        default=None,
        help="Optional device for text encoder (defaults to ranker device)",
    )
    parser.add_argument(
        "--vision-encoder-device",
        type=str,
        default=None,
        help="Optional device for vision encoder (defaults to ranker device)",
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
    parser.add_argument(
        "--mask-power",
        type=float,
        default=1.0,
        help="Spectral mask exponent (1.0 = default, higher = harder mask)",
    )
    parser.add_argument(
        "--mask-floor",
        type=float,
        default=0.0,
        help="Spectral mask floor to reduce warble (0 disables)",
    )
    parser.add_argument(
        "--vocals-highpass-hz",
        type=float,
        default=0.0,
        help="High-pass filter cutoff for vocals stem in Hz (0 disables)",
    )
    parser.add_argument(
        "--vocals-gate-db",
        type=float,
        default=0.0,
        help="Gate vocals below this dB relative to peak (0 disables)",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help="Process only the first N seconds (0 disables, full file)",
    )
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=60.0,
        help="Process audio in chunks of N seconds (0 = no chunking)",
    )
    parser.add_argument(
        "--overlap-seconds",
        type=float,
        default=2.0,
        help="Overlap between chunks for crossfade stitching",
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


def crossfade_chunks(
    chunks: list[torch.Tensor],
    overlap_samples: int,
) -> torch.Tensor:
    """
    Stitch chunks together with linear crossfade in overlapping regions.

    Args:
        chunks: List of (T,) or (C, T) tensors
        overlap_samples: Number of samples that overlap between consecutive chunks

    Returns:
        Single tensor with all chunks stitched together
    """
    if len(chunks) == 1:
        return chunks[0]

    if overlap_samples <= 0:
        return torch.cat(chunks, dim=-1)

    # Create fade curves
    fade_out = torch.linspace(1.0, 0.0, overlap_samples)
    fade_in = torch.linspace(0.0, 1.0, overlap_samples)

    result_parts = []
    for i, chunk in enumerate(chunks):
        if i == 0:
            # First chunk: keep all except overlap region, apply fade_out to end
            non_overlap = chunk[..., :-overlap_samples]
            overlap_region = chunk[..., -overlap_samples:] * fade_out
            result_parts.append(non_overlap)
            result_parts.append(overlap_region)
        elif i == len(chunks) - 1:
            # Last chunk: apply fade_in to start, keep rest
            overlap_region = chunk[..., :overlap_samples] * fade_in
            # Add to previous overlap region
            result_parts[-1] = result_parts[-1] + overlap_region
            result_parts.append(chunk[..., overlap_samples:])
        else:
            # Middle chunks: fade_in at start, fade_out at end
            overlap_start = chunk[..., :overlap_samples] * fade_in
            # Add to previous overlap region
            result_parts[-1] = result_parts[-1] + overlap_start
            # Keep middle
            middle = chunk[..., overlap_samples:-overlap_samples]
            result_parts.append(middle)
            # Fade out end
            overlap_end = chunk[..., -overlap_samples:] * fade_out
            result_parts.append(overlap_end)

    return torch.cat(result_parts, dim=-1)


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
        dtype: torch.dtype,
        description: str,
        candidates: int,
        candidate_batch_size: int | None,
        ranker_batch_size: int | None,
        mask_power: float,
        mask_floor: float,
        vocals_highpass_hz: float,
        vocals_gate_db: float,
        chunk_samples: int = 0,
        overlap_samples: int = 0,
    ):
        self.model = model
        self.processor = processor
        self.device = device
        self.dtype = dtype
        self.description = description
        self.candidates = candidates
        self.candidate_batch_size = candidate_batch_size
        self.ranker_batch_size = ranker_batch_size
        self.mask_power = mask_power
        self.mask_floor = mask_floor
        self.vocals_highpass_hz = vocals_highpass_hz
        self.vocals_gate_db = vocals_gate_db
        self.chunk_samples = chunk_samples
        self.overlap_samples = overlap_samples

    def _apply_vocals_gate(self, vocals: torch.Tensor) -> torch.Tensor:
        if self.vocals_gate_db == 0.0:
            return vocals
        if vocals.numel() == 0:
            return vocals
        squeeze = False
        if vocals.dim() == 1:
            vocals = vocals.unsqueeze(0)
            squeeze = True
        mono = vocals.abs().mean(dim=0, keepdim=True).unsqueeze(0)
        env_win = max(1, int(0.05 * MODEL_SAMPLE_RATE))
        if env_win % 2 == 0:
            env_win += 1
        env = F.avg_pool1d(mono, kernel_size=env_win, stride=1, padding=env_win // 2)
        peak = env.max().item()
        if peak <= 0:
            return vocals.squeeze(0) if squeeze else vocals
        threshold = peak * (10 ** (self.vocals_gate_db / 20.0))
        mask = (env >= threshold).to(vocals.dtype)
        smooth_win = max(1, int(0.01 * MODEL_SAMPLE_RATE))
        if smooth_win % 2 == 0:
            smooth_win += 1
        if smooth_win > 1:
            mask = F.avg_pool1d(
                mask, kernel_size=smooth_win, stride=1, padding=smooth_win // 2
            ).clamp(0.0, 1.0)
        vocals = vocals * mask.squeeze(0)
        return vocals.squeeze(0) if squeeze else vocals

    def _apply_vocals_highpass(self, vocals: torch.Tensor) -> torch.Tensor:
        if self.vocals_highpass_hz <= 0:
            return vocals
        cutoff = self.vocals_highpass_hz
        if cutoff >= MODEL_SAMPLE_RATE / 2:
            return vocals
        if vocals.dim() == 1:
            vocals = vocals.unsqueeze(0)
            filtered = torchaudio.functional.highpass_biquad(
                vocals, MODEL_SAMPLE_RATE, cutoff
            )
            return filtered.squeeze(0)
        return torchaudio.functional.highpass_biquad(
            vocals, MODEL_SAMPLE_RATE, cutoff
        )

    def _postprocess_vocals(self, vocals: torch.Tensor) -> torch.Tensor:
        vocals = self._apply_vocals_highpass(vocals)
        vocals = self._apply_vocals_gate(vocals)
        return vocals

    def _separate_mono_single(self, mono: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Separate a mono audio tensor (single chunk, no chunking).

        Args:
            mono: (1, T) or (T,) tensor at MODEL_SAMPLE_RATE

        Returns:
            (vocals, residual) each as (T,) tensors
        """
        if mono.dim() == 1:
            mono = mono.unsqueeze(0)

        # Convert audio to model dtype before processing
        mono = mono.to(dtype=self.dtype)

        batch = self.processor(
            audios=[mono],
            descriptions=[self.description],
        ).to(self.device)

        with torch.inference_mode():
            result = self.model.separate(
                batch,
                predict_spans=True,
                reranking_candidates=self.candidates,
                candidate_batch_size=self.candidate_batch_size,
                ranker_batch_size=self.ranker_batch_size,
            )

        vocals = result.target[0].cpu()
        residual = result.residual[0].cpu()
        return vocals, residual

    def separate_mono(self, mono: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Separate a mono audio tensor, using chunking if configured.

        Args:
            mono: (1, T) or (T,) tensor at MODEL_SAMPLE_RATE

        Returns:
            (vocals, residual) each as (T,) tensors
        """
        if mono.dim() == 2:
            mono = mono.squeeze(0)

        total_samples = mono.shape[-1]

        # No chunking if disabled or audio is short enough
        if self.chunk_samples <= 0 or total_samples <= self.chunk_samples:
            return self._separate_mono_single(mono)

        # Process in chunks
        logger.info(
            f"Processing {total_samples / MODEL_SAMPLE_RATE:.1f}s audio in "
            f"{self.chunk_samples / MODEL_SAMPLE_RATE:.1f}s chunks"
        )

        vocals_chunks = []
        residual_chunks = []
        step = self.chunk_samples - self.overlap_samples
        chunk_idx = 0

        for start in range(0, total_samples, step):
            end = min(start + self.chunk_samples, total_samples)
            chunk = mono[start:end]

            # Handle last chunk if it's too short
            if chunk.shape[-1] < self.overlap_samples * 2:
                # Pad short final chunk
                chunk = torch.nn.functional.pad(chunk, (0, self.overlap_samples * 2 - chunk.shape[-1]))

            chunk_idx += 1
            logger.info(f"  Chunk {chunk_idx}: {start / MODEL_SAMPLE_RATE:.1f}s - {end / MODEL_SAMPLE_RATE:.1f}s")

            vocals, residual = self._separate_mono_single(chunk)
            vocals_chunks.append(vocals)
            residual_chunks.append(residual)

            if end >= total_samples:
                break

        # Crossfade overlapping regions
        vocals = crossfade_chunks(vocals_chunks, self.overlap_samples)
        residual = crossfade_chunks(residual_chunks, self.overlap_samples)

        # Trim to original length
        vocals = vocals[:total_samples]
        residual = residual[:total_samples]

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
        if self.mask_power != 1.0:
            vocals_mag = vocals_mag.pow(self.mask_power)
            residual_mag = residual_mag.pow(self.mask_power)
        denom = vocals_mag + residual_mag + eps
        vocals_mask = vocals_mag / denom
        residual_mask = residual_mag / denom
        if self.mask_floor > 0.0:
            floor = self.mask_floor
            vocals_mask = vocals_mask.clamp(floor, 1.0 - floor)
            residual_mask = residual_mask.clamp(floor, 1.0 - floor)
            denom = vocals_mask + residual_mask + eps
            vocals_mask = vocals_mask / denom
            residual_mask = residual_mask / denom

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
            vocals = self._postprocess_vocals(vocals)
            return vocals.unsqueeze(0), residual.unsqueeze(0)

        # Stereo input - use selected mode
        mode_handlers: dict[StereoMode, Callable] = {
            StereoMode.MONO: self.process_mono_mode,
            StereoMode.SEPARATE: self.process_separate_mode,
            StereoMode.MID_SIDE: self.process_mid_side_mode,
            StereoMode.SPECTRAL: self.process_spectral_mode,
        }

        handler = mode_handlers[mode]
        vocals, residual = handler(waveform)
        vocals = self._postprocess_vocals(vocals)
        return vocals, residual


def main() -> None:
    args = parse_args()
    if args.mask_power <= 0:
        raise ValueError("--mask-power must be > 0")
    if not (0.0 <= args.mask_floor < 0.5):
        raise ValueError("--mask-floor must be in [0, 0.5)")
    if args.vocals_highpass_hz < 0:
        raise ValueError("--vocals-highpass-hz must be >= 0")
    if args.max_seconds < 0:
        raise ValueError("--max-seconds must be >= 0")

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
    if args.max_seconds > 0:
        max_samples = int(args.max_seconds * original_sr)
        if max_samples <= 0:
            raise ValueError("--max-seconds is too small for the current sample rate")
        if waveform.shape[1] > max_samples:
            waveform = waveform[:, :max_samples]
            logger.info(
                "Trimmed input to first %.1fs (%d samples)",
                args.max_seconds,
                max_samples,
            )

    # Resample to model's sample rate
    waveform_48k = resample(waveform, original_sr, MODEL_SAMPLE_RATE)

    # Load model and processor
    logger.info(f"Loading model: {args.model}")
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map[args.dtype]

    model = SAMAudio.from_pretrained(args.model)
    processor = SAMAudioProcessor.from_pretrained(args.model)

    # Optional multi-GPU offload (decoder/rankers) if available
    num_gpus = torch.cuda.device_count()
    device = args.device
    decoder_device = args.decoder_device
    ranker_device = args.ranker_device
    text_device = args.text_encoder_device
    vision_device = args.vision_encoder_device
    if ranker_device is not None:
        text_device = text_device or ranker_device
        vision_device = vision_device or ranker_device
    if (
        decoder_device is None
        and ranker_device is None
        and text_device is None
        and vision_device is None
        and torch.cuda.is_available()
        and num_gpus >= 3
        and str(device).startswith("cuda")
    ):
        decoder_device = "cuda:1"
        ranker_device = "cuda:2"
        text_device = ranker_device
        vision_device = ranker_device
        logger.info(
            "Using multi-GPU offload: main=%s decoder=%s ranker=%s",
            device,
            decoder_device,
            ranker_device,
        )

    model = model.eval().to(device=device, dtype=dtype)
    logger.info(f"Model loaded on {device} with dtype {args.dtype}")

    aux_dtype = torch.float32
    if decoder_device is not None and hasattr(model.audio_codec, "decoder"):
        model.audio_codec.decoder.to(device=decoder_device, dtype=dtype)
        logger.info(f"Moved DACVAE decoder to {decoder_device}")
    if text_device is not None:
        model.text_encoder.to(device=text_device, dtype=aux_dtype)
    if vision_device is not None:
        model.vision_encoder.to(device=vision_device, dtype=aux_dtype)
    if ranker_device is not None:
        if model.text_ranker is not None:
            model.text_ranker.to(device=ranker_device, dtype=aux_dtype)
        if model.visual_ranker is not None:
            model.visual_ranker.to(device=ranker_device, dtype=aux_dtype)
    else:
        if model.text_ranker is not None:
            model.text_ranker.to(device=device, dtype=aux_dtype)
        if model.visual_ranker is not None:
            model.visual_ranker.to(device=device, dtype=aux_dtype)

    # Calculate chunking parameters
    chunk_seconds = args.chunk_seconds
    chunk_samples = int(chunk_seconds * MODEL_SAMPLE_RATE) if chunk_seconds > 0 else 0
    overlap_samples = int(args.overlap_seconds * MODEL_SAMPLE_RATE) if chunk_seconds > 0 else 0

    # Create separator
    separator = VocalSeparator(
        model=model,
        processor=processor,
        device=device,
        dtype=dtype,
        description=args.description,
        candidates=args.candidates,
        candidate_batch_size=args.candidate_batch_size,
        ranker_batch_size=args.ranker_batch_size,
        mask_power=args.mask_power,
        mask_floor=args.mask_floor,
        vocals_highpass_hz=args.vocals_highpass_hz,
        vocals_gate_db=args.vocals_gate_db,
        chunk_samples=chunk_samples,
        overlap_samples=overlap_samples,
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
