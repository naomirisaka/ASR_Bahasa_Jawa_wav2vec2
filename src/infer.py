"""Inferensi dan decoding CTC, termasuk untuk demo (file audio atau mikrofon).  [Anggota 5 - Shan]

Kontrak:
    - ``transcribe(wav, sr, model, processor)`` menerima audio sample rate APA PUN (mikrofon biasanya 44,1/48 kHz)
      dan wajib me-resample ke 16 kHz dengan ``audio.resample`` sebelum masuk processor
    - ``predict_manifest`` menghasilkan ``list[Prediction]`` (reference = kolom ``text`` asli) untuk metrics.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from structs import Paths, Prediction


def load_trained(model_dir):
    """TODO(Shan): Wav2Vec2Processor.from_pretrained(model_dir), Wav2Vec2ForCTC.from_pretrained(model_dir), .eval()."""
    raise NotImplementedError("infer.load_trained belum diimplementasikan (Anggota 5)")


def transcribe(wav: np.ndarray, sr: int, model, processor) -> str:
    """TODO(Shan): audio.to_mono + audio.resample -> processor -> logits -> argmax (greedy) -> batch_decode."""
    raise NotImplementedError("infer.transcribe belum diimplementasikan (Anggota 5)")


def predict_manifest(df: pd.DataFrame, paths: Paths, model, processor, batch_size: int = 8) -> list[Prediction]:
    """TODO(Shan): untuk tiap Utterance (data.iter_utterances): audio.load_segment -> transcribe -> Prediction."""
    raise NotImplementedError("infer.predict_manifest belum diimplementasikan (Anggota 5)")
