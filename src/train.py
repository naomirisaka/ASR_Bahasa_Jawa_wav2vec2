"""Fine-tuning wav2vec 2.0 dengan CTC.  [Anggota 3 - Alfansya]

Kontrak:
    - data: ``data.load_manifest(paths, "train"/"val")``; JANGAN pakai test untuk memilih konfigurasi
    - konfigurasi: ``structs.ExperimentConfig``; simpan ``cfg.save(paths.run_dir(cfg.exp_id) / "config.json")``
    - checkpoint terbaik dipilih dari WER validation; output di ``paths.run_dir(cfg.exp_id)``
    - metrik validation memakai ``metrics.corpus_scores`` agar sama dengan evaluasi akhir

Catat untuk laporan (Bab 5.5, 6, Lampiran D): GPU, waktu per epoch, total waktu, log loss/WER.
"""
from __future__ import annotations

import pandas as pd

from structs import ExperimentConfig, Paths


def prepare_dataset(df: pd.DataFrame, paths: Paths, processor, cfg: ExperimentConfig):
    """TODO(Alfansya): filter ``duration <= cfg.max_duration_s``; ``data.to_hf_dataset``; ``.map()`` yang memanggil
    ``audio.load_segment`` -> ``processor(audio, sampling_rate=16000).input_values[0]`` dan
    ``processor.tokenizer(text_norm).input_ids`` sebagai ``labels``."""
    raise NotImplementedError("train.prepare_dataset belum diimplementasikan (Anggota 3)")


def make_compute_metrics(processor):
    """TODO(Alfansya): fungsi untuk Trainer: argmax logits -> processor.batch_decode -> metrics.corpus_scores."""
    raise NotImplementedError("train.make_compute_metrics belum diimplementasikan (Anggota 3)")


def train(cfg: ExperimentConfig, paths: Paths):
    """TODO(Alfansya): TrainingArguments(output_dir=paths.run_dir(cfg.exp_id), seed=cfg.seed, ...) + Trainer.
    Return path checkpoint terbaik."""
    raise NotImplementedError("train.train belum diimplementasikan (Anggota 3)")
