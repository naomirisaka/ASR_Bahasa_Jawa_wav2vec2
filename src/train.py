"""Fine-tuning wav2vec 2.0 dengan CTC.  [Anggota 3 - Alfansya; draf awal oleh Ferdin supaya Colab bisa jalan, silakan ubah]

Kontrak:
    - data: ``data.load_manifest(paths, "train"/"val")``; JANGAN pakai test untuk memilih konfigurasi
    - konfigurasi: ``structs.ExperimentConfig``; simpan ``cfg.save(paths.run_dir(cfg.exp_id) / "config.json")``
    - checkpoint terbaik dipilih dari WER validation; output di ``paths.run_dir(cfg.exp_id)``
    - metrik validation memakai ``metrics.corpus_scores`` agar sama dengan evaluasi akhir

Catat untuk laporan (Bab 5.5, 6, Lampiran D): GPU, waktu per epoch, total waktu, log loss/WER.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd

import audio, data, model
from structs import TARGET_SR, ExperimentConfig, Paths, Utterance
from text import normalize


def prepare_dataset(df: pd.DataFrame, paths: Paths, processor, cfg: ExperimentConfig):
    """Manifest -> dataset ``{"input_values", "labels"}``. Segmen lebih panjang dari ``cfg.max_duration_s`` dibuang."""
    df = df[df.duration <= cfg.max_duration_s]
    ds = data.to_hf_dataset(df, paths)

    def encode(row):
        utt = Utterance.from_row(row)
        wav = audio.load_segment(utt, paths)
        return {"input_values": processor(wav, sampling_rate=TARGET_SR).input_values[0],
                "labels": processor.tokenizer(utt.text_norm).input_ids}

    return ds.map(encode, remove_columns=ds.column_names)


def make_compute_metrics(processor):
    """WER/CER corpus-level (jiwer) atas teks yang dinormalisasi, aturan sama dengan KESEPAKATAN poin 3-4.

    shortcut: dihitung langsung dengan jiwer, belum lewat metrics.corpus_scores (Nao belum selesai);
    ganti ke metrics.corpus_scores bila sudah ada supaya angka validation = angka evaluasi akhir.
    """
    import jiwer

    def compute(pred) -> dict:
        label_ids = np.where(pred.label_ids == -100, processor.tokenizer.pad_token_id, pred.label_ids)
        hyps = [normalize(t) for t in processor.batch_decode(np.argmax(pred.predictions, axis=-1))]
        refs = [normalize(t) for t in processor.batch_decode(label_ids, group_tokens=False)]
        pairs = [(r, h) for r, h in zip(refs, hyps) if r]  # jiwer menolak referensi kosong
        refs, hyps = zip(*pairs)
        return {"wer": jiwer.wer(list(refs), list(hyps)), "cer": jiwer.cer(list(refs), list(hyps))}

    return compute


def last_complete_checkpoint(ckpt_dir) -> str | None:
    """Checkpoint terbaru yang lengkap, atau None. Trainer menulis ``trainer_state.json`` paling akhir, jadi folder tanpa
    file itu tertinggal setengah jalan (runtime putus atau Drive belum selesai sinkron) dan dilewati."""
    from pathlib import Path

    done = [p for p in Path(ckpt_dir).glob("checkpoint-*") if (p / "trainer_state.json").exists()]
    return str(max(done, key=lambda p: int(p.name.split("-")[1]))) if done else None


def freeze_encoder_callback(model, steps: int):
    """Hanya ``lm_head`` yang dilatih selama ``steps`` step pertama, lalu seluruh encoder dibuka (resep paper wav2vec 2.0).

    Mencegah encoder pretrained rusak oleh gradien besar dari ``lm_head`` yang masih acak. Aman untuk resume:
    status dihitung ulang dari ``state.global_step``.
    """
    from transformers import TrainerCallback

    params = [p for p in model.wav2vec2.parameters() if p.requires_grad]  # feature encoder yang sudah beku tetap beku

    class _Freeze(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            for p in params:
                p.requires_grad = state.global_step >= steps

        def on_step_end(self, args, state, control, **kw):
            if state.global_step == steps:
                for p in params:
                    p.requires_grad = True

    return _Freeze()


def train(cfg: ExperimentConfig, paths: Paths):
    """Fine-tuning dengan ``Trainer``. Return path model terbaik (``<run>/best``, berisi model + processor).

    Tahan putus runtime (Colab): checkpoint disimpan tiap ``cfg.eval_steps`` di ``<run>/checkpoints``. Jalankan fungsi ini
    lagi dengan ``cfg`` yang SAMA dan training dilanjutkan dari checkpoint terakhir.
    ``cfg.extra["limit"] = N`` memakai N segmen pertama saja (smoke test). ``cfg.extra["gradient_checkpointing"]`` = True
    bila VRAM kurang. ``cfg.extra["freeze_transformer_steps"] = N`` melatih ``lm_head`` saja selama N step pertama
    (untuk wav2vec2-base yang macet di keluaran blank).
    """
    import torch
    from transformers import Trainer, TrainingArguments, set_seed

    set_seed(cfg.seed)
    run = paths.run_dir(cfg.exp_id)
    ckpt_dir = run / "checkpoints"
    cfg.save(run / "config.json")

    processor = model.build_processor(paths, cfg.checkpoint)
    limit = cfg.extra.get("limit")
    sets = {s: data.load_manifest(paths, s) for s in ("train", "val")}  # test TIDAK dipakai di sini
    train_ds, val_ds = (prepare_dataset(df.head(limit) if limit else df, paths, processor, cfg) for df in sets.values())

    batch = cfg.per_device_train_batch_size
    total_steps = math.ceil(len(train_ds) / (batch * cfg.gradient_accumulation_steps)) * cfg.num_train_epochs
    args = TrainingArguments(
        output_dir=str(ckpt_dir),
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=batch,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_train_epochs=cfg.num_train_epochs,
        learning_rate=cfg.learning_rate,
        warmup_steps=int(cfg.warmup_ratio * total_steps),
        weight_decay=cfg.weight_decay,
        fp16=cfg.fp16 and torch.cuda.is_available(),
        gradient_checkpointing=cfg.extra.get("gradient_checkpointing", False),
        eval_strategy="steps", eval_steps=cfg.eval_steps,
        save_strategy="steps", save_steps=cfg.eval_steps, save_total_limit=cfg.save_total_limit,
        load_best_model_at_end=True, metric_for_best_model="wer", greater_is_better=False,
        logging_steps=25, seed=cfg.seed, report_to="none",
    )
    net = model.build_model(cfg, processor)
    freeze = cfg.extra.get("freeze_transformer_steps", 0)
    trainer = Trainer(
        model=net, args=args, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=model.DataCollatorCTCWithPadding(processor),
        compute_metrics=make_compute_metrics(processor), processing_class=processor,
        callbacks=[freeze_encoder_callback(net, freeze)] if freeze else None,
    )
    last = last_complete_checkpoint(ckpt_dir)
    if last:
        print("Melanjutkan dari", last)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=last)

    best = run / "best"
    trainer.save_model(str(best))
    processor.save_pretrained(str(best))
    (run / "log_history.json").write_text(json.dumps(
        {"train_seconds_this_session": round(time.time() - t0), "log_history": trainer.state.log_history}, indent=1))
    return best
