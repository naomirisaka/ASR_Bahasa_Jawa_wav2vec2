"""Evaluasi WER dan CER serta bahan analisis kesalahan.  [Anggota 4 - Nao]

Aturan wajib (KESEPAKATAN poin 3-4):
    - referensi DAN prediksi dinormalisasi dengan ``text.normalize`` sebelum diskor
    - corpus-level: ``jiwer.wer(list_ref, list_hyp)`` dan ``jiwer.cer(list_ref, list_hyp)`` atas seluruh split,
      BUKAN rata-rata WER per ujaran
    - spasi ikut dihitung sebagai karakter pada CER
    - pasangan dengan referensi kosong setelah normalisasi dikeluarkan (jiwer menolak referensi kosong)

Analisis (Bab 8): gabungkan Prediction dengan manifest lewat ``utt_id`` untuk dapat
speaker_id, dialek, quality, environment, events.
"""
from __future__ import annotations

import pandas as pd

from structs import EvalResult, Prediction


def corpus_scores(predictions: list[Prediction], exp_id: str = "", split: str = "") -> EvalResult:
    """TODO(Nao): normalisasi ref/hyp -> jiwer.process_words (WER + S/D/I) dan jiwer.process_characters (CER)."""
    raise NotImplementedError("metrics.corpus_scores belum diimplementasikan (Anggota 4)")


def per_utterance_table(predictions: list[Prediction], manifest: pd.DataFrame) -> pd.DataFrame:
    """TODO(Nao): tabel per ujaran (utt_id, ref, hyp, wer, cer + metadata) untuk contoh hasil dan analisis."""
    raise NotImplementedError("metrics.per_utterance_table belum diimplementasikan (Anggota 4)")


def scores_by(predictions: list[Prediction], manifest: pd.DataFrame, column: str) -> pd.DataFrame:
    """TODO(Nao): WER/CER corpus-level per kelompok nilai ``column`` (speaker_id, dialek, quality, ...)."""
    raise NotImplementedError("metrics.scores_by belum diimplementasikan (Anggota 4)")
