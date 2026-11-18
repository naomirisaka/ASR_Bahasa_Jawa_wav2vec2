"""Preprocessing audio.  [Anggota 2 - Ferdin]

Sudah tersedia (dipakai bersama, jangan ubah signature tanpa kabar ke kelompok):
    load_segment(utt, paths) -> np.ndarray float32 mono 16 kHz

Keputusan preprocessing (bahan laporan Bab 5.1, diukur pada 1.505 segmen manifest, korpus 859ae20):
    - Normalisasi amplitudo: level antar penutur berbeda ±20 dB (median RMS K3_S06 -35,6 dB, K3_S03 -16 dB),
      tetapi z-normalisasi feature extractor sudah menyamakannya. ``normalize_amplitude`` hanya untuk didengar/diplot.
    - VAD/trimming tidak dipakai: hening di awal-akhir segmen hanya 4% dari total durasi (median ±0,1 s) karena
      batas segmen di annotation sudah rapat; CTC memetakan hening ke token blank.
    - Segmentasi tambahan tidak perlu: segmen annotation paling panjang 24,2 s (< batas ±30 s).
"""
from __future__ import annotations

import numpy as np
import soundfile as sf

from structs import TARGET_SR, Paths, Utterance


def resample(wav: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """Resample ke ``target_sr``. Dipakai untuk input demo/mikrofon dan file korpus yang bukan 16 kHz (sejak korpus 859ae20 tidak ada lagi)."""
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


def normalize_amplitude(wav: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Hapus DC offset lalu skalakan supaya puncak = ``peak``. Untuk didengar/diplot (notebook, demo).

    Tidak dipasang di jalur training/inferensi: feature extractor (``do_normalize=True``) sudah melakukan
    z-normalisasi per ujaran, (x - mean) / std, yang kebal terhadap skala dan DC. Hasilnya sama persis
    dengan atau tanpa fungsi ini (dibuktikan di tests/test_audio_model.py). Clipping tidak bisa diperbaiki di sini.
    """
    wav = wav - wav.mean()
    return (wav * (peak / max(float(np.abs(wav).max()), 1e-8))).astype(np.float32)
