"""Preprocessing audio.  [Anggota 2 - Ferdin]

Sudah tersedia (dipakai bersama, jangan ubah signature tanpa kabar ke kelompok):
    load_segment(utt, paths) -> np.ndarray float32 mono 16 kHz

TODO Ferdin:
    - normalisasi amplitudo (catatan: feature extractor XLS-R sudah zero-mean unit-variance
      bila ``do_normalize=True``; jelaskan di laporan apakah perlu langkah tambahan)
    - (opsional) VAD / trimming hening di awal-akhir segmen
"""
from __future__ import annotations

import numpy as np
import soundfile as sf

from structs import TARGET_SR, Paths, Utterance


def resample(wav: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """Resample ke ``target_sr``. Dipakai untuk 3 file K3/S05 yang 48 kHz dan input demo/mikrofon."""
    if orig_sr == target_sr:
        return wav
    import librosa

    return librosa.resample(wav, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)


def to_mono(wav: np.ndarray) -> np.ndarray:
    return wav if wav.ndim == 1 else wav.mean(axis=1)


def load_segment(utt: Utterance, paths: Paths, target_sr: int = TARGET_SR) -> np.ndarray:
    """Baca potongan ``utt.start``-``utt.end`` dari file asli, mono, float32 [-1, 1], ``target_sr`` Hz.

    Hanya potongan itu yang dibaca dari disk (tidak memuat seluruh file).
    """
    path = paths.corpus_data / utt.path
    with sf.SoundFile(str(path)) as f:
        sr = f.samplerate
        f.seek(int(round(utt.start * sr)))
        wav = f.read(int(round((utt.end - utt.start) * sr)), dtype="float32", always_2d=False)
    return resample(to_mono(wav), sr, target_sr)


def normalize_amplitude(wav: np.ndarray) -> np.ndarray:
    """TODO(Ferdin): normalisasi amplitudo. Saat ini dikembalikan apa adanya."""
    return wav
