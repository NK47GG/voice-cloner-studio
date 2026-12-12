"""Utilitas decoding, penyesuaian tempo (atempo), cross-fade, dan stitching audio bebas pydub (Python 3.10-3.13)."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
import numpy as np
import soundfile as sf

TARGET_SR = 24000


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def decode_audio_bytes(audio_bytes: bytes, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Decode bytes WAV/MP3/OGG menjadi mono float32 array pada target_sr."""
    try:
        data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if sr == target_sr:
            return np.asarray(data, dtype=np.float32), target_sr
    except Exception:
        pass

    if not has_ffmpeg():
        raise RuntimeError("Format audio bukan WAV standar dan ffmpeg tidak ditemukan di sistem.")

    with tempfile.TemporaryDirectory(prefix="vc_dec_") as tmp:
        in_path = os.path.join(tmp, "in_audio")
        out_path = os.path.join(tmp, "out.wav")
        with open(in_path, "wb") as f:
            f.write(audio_bytes)
        subprocess.run(
            ["ffmpeg", "-y", "-i", in_path, "-ac", "1", "-ar", str(target_sr), out_path],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        data, sr = sf.read(out_path, dtype="float32", always_2d=False)
        return np.asarray(data, dtype=np.float32), sr


def adjust_speed_preserving_pitch(
    wav: np.ndarray,
    sr: int,
    speed: float,
) -> np.ndarray:
    """Ubah tempo audio menggunakan ffmpeg atempo (menjaga pitch suara)."""
    speed = max(0.75, min(1.35, float(speed)))
    if abs(speed - 1.0) < 0.02 or len(wav) < int(0.1 * sr):
        return wav

    if has_ffmpeg():
        with tempfile.TemporaryDirectory(prefix="vc_spd_") as tmp:
            in_wav = os.path.join(tmp, "in.wav")
            out_wav = os.path.join(tmp, "out.wav")
            sf.write(in_wav, wav, sr, subtype="PCM_16")
            subprocess.run(
                ["ffmpeg", "-y", "-i", in_wav, "-af", f"atempo={speed:.3f}", out_wav],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            adjusted, _ = sf.read(out_wav, dtype="float32", always_2d=False)
            return np.asarray(adjusted, dtype=np.float32)

    # Fallback ringan bila ffmpeg tidak tersedia lokal
    new_len = max(1, int(len(wav) / speed))
    old_idx = np.linspace(0, len(wav) - 1, num=new_len, dtype=np.float32)
    return np.interp(old_idx, np.arange(len(wav), dtype=np.float32), wav).astype(np.float32)


def _apply_fade(wav: np.ndarray, sr: int, fade_sec: float = 0.01) -> np.ndarray:
    out = wav.copy()
    fade = min(int(fade_sec * sr), len(out) // 4)
    if fade > 0:
        out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out


def stitch_segments(
    segment_waves: list[np.ndarray],
    speeds: list[float],
    pauses_ms: list[int],
    sr: int = TARGET_SR,
) -> tuple[bytes, bytes | None, float]:
    """Gabungkan semua segmen audio dengan tempo & jeda per segmen, kembalikan (wav_bytes, mp3_bytes, durasi_detik)."""
    if not segment_waves:
        raise ValueError("Tidak ada segmen audio untuk digabungkan.")

    parts: list[np.ndarray] = []
    total = len(segment_waves)
    for idx, (wav, spd, pause_ms) in enumerate(zip(segment_waves, speeds, pauses_ms)):
        proc = adjust_speed_preserving_pitch(wav, sr=sr, speed=spd)
        proc = _apply_fade(proc, sr=sr)
        parts.append(proc)
        if idx < total - 1 and pause_ms > 0:
            silence = np.zeros(int(sr * (int(pause_ms) / 1000.0)), dtype=np.float32)
            parts.append(silence)

    full_wav = np.concatenate(parts)
    peak = float(np.max(np.abs(full_wav))) if len(full_wav) > 0 else 0.0
    if peak > 0:
        full_wav = (full_wav / peak) * 0.89

    wav_buf = io.BytesIO()
    sf.write(wav_buf, full_wav, sr, format="WAV", subtype="PCM_16")
    wav_bytes = wav_buf.getvalue()

    mp3_bytes: bytes | None = None
    if has_ffmpeg():
        with tempfile.TemporaryDirectory(prefix="vc_mp3_") as tmp:
            wpath = os.path.join(tmp, "full.wav")
            mpath = os.path.join(tmp, "full.mp3")
            with open(wpath, "wb") as f:
                f.write(wav_bytes)
            subprocess.run(
                ["ffmpeg", "-y", "-i", wpath, "-codec:a", "libmp3lame", "-b:a", "192k", mpath],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            with open(mpath, "rb") as f:
                mp3_bytes = f.read()

    duration_sec = len(full_wav) / float(sr)
    return wav_bytes, mp3_bytes, duration_sec
