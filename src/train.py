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
from pathlib import Path

import numpy as np
import pandas as pd

import audio, data, model
from structs import TARGET_SR, ExperimentConfig, Paths, Utterance
from text import build_vocab, normalize, save_vocab


def prepare_dataset(df: pd.DataFrame, paths: Paths, processor, cfg: ExperimentConfig, spelling_map: dict | None = None):
    """Manifest -> dataset ``{"input_values", "labels"}``. Segmen lebih panjang dari ``cfg.max_duration_s`` dibuang.
    ``spelling_map`` (``spelling.load_map``): label memakai ejaan K7."""
    df = df[df.duration <= cfg.max_duration_s]
    if spelling_map:
        import spelling

        df = df.assign(text_norm=df.text_norm.map(lambda t: spelling.harmonize(t, spelling_map)))
    ds = data.to_hf_dataset(df, paths)

    def encode(row):
        utt = Utterance.from_row(row)
        wav = audio.load_segment(utt, paths)
        return {"input_values": processor(wav, sampling_rate=TARGET_SR).input_values[0],
                "labels": processor.tokenizer(utt.text_norm).input_ids}

    return ds.map(encode, remove_columns=ds.column_names)


class SpeedPerturb:
    """Speed perturbation (Ko dkk., 2015, "Audio Augmentation for Speech Recognition", Interspeech): setiap kali sampel
    training diambil, audio dipercepat/diperlambat dengan faktor acak dari ``rates`` (mis. 0,9 / 1,0 / 1,1) lewat
    resampling, sehingga tempo dan nada ikut berubah. Label tetap. Hanya untuk training, validation memakai audio asli.

    Dibungkus di atas dataset hasil ``prepare_dataset``; ``input_values`` sudah z-normalisasi, dan resampling hampir
    tidak mengubah rata-rata dan varians sinyal.
    """

    def __init__(self, ds, rates):
        self.ds, self.rates = ds, list(rates)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        import random

        import librosa

        item, rate = self.ds[i], random.choice(self.rates)  # random di-seed oleh set_seed Trainer
        if rate == 1.0:
            return item
        x = np.asarray(item["input_values"], dtype=np.float32)  # faktor r: durasi menjadi 1/r kali
        return {**item, "input_values": librosa.resample(x, orig_sr=TARGET_SR * rate, target_sr=TARGET_SR)}


def official_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Label validation = referensi skor resmi (``normalize``). Disfluency hanya dibuang dari label TRAINING."""
    return df.assign(text_norm=df.text.map(normalize))


def raw_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Label TANPA normalisasi (run pembanding): transkrip asli, hanya spasi berlebih dirapikan."""
    return df.assign(text_norm=df.text.map(lambda t: " ".join(t.split())))


def make_compute_metrics(processor, spelling_map: dict | None = None):
    """WER/CER corpus-level (jiwer) atas teks yang dinormalisasi, aturan sama dengan KESEPAKATAN poin 3-4.
    ``spelling_map``: prediksi juga disamakan ke ejaan K7 (referensi sudah, lewat label ``prepare_dataset``).

    shortcut: dihitung langsung dengan jiwer, belum lewat metrics.corpus_scores (Nao belum selesai);
    ganti ke metrics.corpus_scores bila sudah ada supaya angka validation = angka evaluasi akhir.
    """
    import jiwer

    def compute(pred) -> dict:
        label_ids = np.where(pred.label_ids == -100, processor.tokenizer.pad_token_id, pred.label_ids)
        hyps = [normalize(t) for t in processor.batch_decode(np.argmax(pred.predictions, axis=-1))]
        if spelling_map:
            import spelling

            hyps = [spelling.harmonize(h, spelling_map) for h in hyps]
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


TIME_FILE = "train_time.json"  # riwayat sesi training, ditulis ke setiap checkpoint


def previous_sessions(checkpoint: str | None) -> list[dict]:
    """Riwayat sesi sebelum ``checkpoint`` (dibaca dari ``TIME_FILE`` di folder checkpoint itu).

    Checkpoint dari versi kode lama tidak punya file ini: waktunya dicatat ``None`` (tidak diketahui), bukan 0.
    """
    if not checkpoint:
        return []
    f = Path(checkpoint) / TIME_FILE
    if f.exists():
        return json.loads(f.read_text())
    return [{"start_step": 0, "end_step": int(Path(checkpoint).name.split("-")[1]), "seconds": None}]


def total_seconds(sessions: list[dict]) -> int | None:
    """Jumlah waktu semua sesi, atau None bila ada sesi yang waktunya tidak diketahui."""
    secs = [s["seconds"] for s in sessions]
    return None if None in secs else sum(secs)


def gpu_info() -> dict:
    """Nama GPU dan VRAM total (GiB) perangkat CUDA yang dipakai, atau ``None`` bila training di CPU."""
    import torch

    if not torch.cuda.is_available():
        return {"gpu": None, "vram_total_gb": None}
    dev = torch.cuda.current_device()
    return {"gpu": torch.cuda.get_device_name(dev),
            "vram_total_gb": round(torch.cuda.get_device_properties(dev).total_memory / 2**30, 2)}


def vram_peak_gb() -> float | None:
    """VRAM puncak (GiB) yang dicadangkan PyTorch sejak ``torch.cuda.reset_peak_memory_stats``, atau ``None`` di CPU.

    Memakai memori *reserved* (dialokasikan + cache allocator), yaitu jumlah yang harus disediakan GPU, sehingga bisa
    dibandingkan langsung dengan VRAM total untuk menilai apakah konfigurasi muat di GPU lain (mis. T4 16 GB).
    """
    import torch

    return round(torch.cuda.max_memory_reserved() / 2**30, 2) if torch.cuda.is_available() else None


def train_time_callback(start_step: int, previous: list[dict]):
    """Mencatat waktu, GPU, dan VRAM puncak per sesi training ke setiap checkpoint, supaya tetap utuh walau runtime putus.

    ``Trainer`` hanya mengukur sesi yang sedang berjalan (``train_runtime``), jadi run yang di-resume kehilangan waktu
    sesi sebelumnya. Callback ini menulis ``previous`` + sesi saat ini ke ``<checkpoint>/train_time.json`` setiap kali
    checkpoint disimpan. Saat resume, riwayat dibaca lagi dengan ``previous_sessions``. Waktu sejak checkpoint terakhir
    sampai runtime putus tidak tercatat, karena step itu memang diulang di sesi berikutnya. GPU dicatat per sesi karena
    sesi hasil resume bisa mendapat GPU yang berbeda.
    """
    from transformers import TrainerCallback

    class _Time(TrainerCallback):
        t0 = None
        gpu = None

        def sessions(self, state) -> list[dict]:
            if self.t0 is None or state.global_step <= start_step:  # tidak ada step baru (mis. run sudah selesai)
                return list(previous)
            return previous + [{"start_step": start_step, "end_step": state.global_step,
                                "seconds": round(time.time() - self.t0), **self.gpu,
                                "vram_peak_gb": vram_peak_gb()}]

        def on_train_begin(self, args, state, control, **kw):
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            self.gpu = gpu_info()
            self.t0 = time.time()

        def on_save(self, args, state, control, **kw):
            ckpt = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            if ckpt.is_dir():
                (ckpt / TIME_FILE).write_text(json.dumps(self.sessions(state), indent=1))

    return _Time()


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


def evaluate_checkpoint(model_dir, paths: Paths, batch_size: int = 8, max_duration_s: float = 20.0,
                        limit: int | None = None, spelling_map: dict | None = None) -> dict:
    """WER/CER validation model hasil fine-tuning (folder ``best/``), dihitung dengan cara yang sama seperti saat training.

    Dipakai untuk memastikan model yang tersimpan utuh dan bisa dimuat ulang: hasilnya harus sama dengan ``eval_wer``
    terbaik di ``log_history.json``. Samakan ``batch_size`` dengan ``per_device_train_batch_size`` run tersebut, karena
    wav2vec2-base (tanpa attention mask) ikut terpengaruh padding dalam batch. Hanya memakai split validation.
    """
    import tempfile

    import torch
    from transformers import Trainer, TrainingArguments, Wav2Vec2ForCTC, Wav2Vec2Processor

    processor = Wav2Vec2Processor.from_pretrained(model_dir)
    net = Wav2Vec2ForCTC.from_pretrained(model_dir)
    df = official_labels(data.load_manifest(paths, "val"))
    ds = prepare_dataset(df.head(limit) if limit else df, paths, processor,
                         ExperimentConfig(exp_id="eval", max_duration_s=max_duration_s), spelling_map)
    args = TrainingArguments(output_dir=tempfile.mkdtemp(), per_device_eval_batch_size=batch_size,
                             fp16=torch.cuda.is_available(), report_to="none")  # fp16 seperti evaluasi saat training
    trainer = Trainer(model=net, args=args, eval_dataset=ds, data_collator=model.DataCollatorCTCWithPadding(processor),
                      compute_metrics=make_compute_metrics(processor, spelling_map), processing_class=processor)
    return {"n_segments": len(ds), **trainer.evaluate()}


def summarize_runs(runs_dir) -> pd.DataFrame:
    """Ringkasan semua run di ``runs_dir`` (folder berisi ``<exp_id>/config.json`` dan ``log_history.json``).

    Satu baris per run: variabel konfigurasi utama, WER/CER validation terbaik dan step-nya, waktu training, GPU, dan
    VRAM puncak. Diurutkan dari WER terbaik. ``menit`` memakai ``train_seconds_total`` (semua sesi); run yang dibuat
    sebelum pencatatan waktu kumulatif tidak punya angka ini, jadi ``menit``, ``gpu``, dan ``vram_puncak_gb`` kosong.
    """
    rows = []
    for run in sorted(Path(runs_dir).iterdir()):
        log, cfg_file = run / "log_history.json", run / "config.json"
        if not (log.exists() and cfg_file.exists()):
            continue
        out = json.loads(log.read_text())
        ev = [x for x in out["log_history"] if "eval_wer" in x]
        if not ev:
            continue
        b = min(ev, key=lambda x: x["eval_wer"])
        cfg = ExperimentConfig.load(cfg_file)
        sessions = out.get("sessions", [])
        total = out.get("train_seconds_total")
        rows.append({
            "exp_id": run.name, "checkpoint": cfg.checkpoint.split("/")[-1], "lr": cfg.learning_rate,
            "batch": f"{cfg.per_device_train_batch_size}x{cfg.gradient_accumulation_steps}",
            "epoch": cfg.num_train_epochs, "mask_time_prob": cfg.mask_time_prob,
            "ejaan_k7": bool(cfg.extra.get("spelling_map")),  # True: WER dihitung dengan ejaan disamakan
            "best_step": b["step"], "wer": b["eval_wer"], "cer": b["eval_cer"],
            "menit": round(total / 60) if total is not None else None,
            "sesi": len(sessions) or None,
            "gpu": ", ".join(sorted({s["gpu"] for s in sessions if s.get("gpu")})) or None,
            "vram_puncak_gb": max((s["vram_peak_gb"] for s in sessions if s.get("vram_peak_gb")), default=None),
        })
    return pd.DataFrame(rows).sort_values("wer").reset_index(drop=True)


def train(cfg: ExperimentConfig, paths: Paths):
    """Fine-tuning dengan ``Trainer``. Return path model terbaik (``<run>/best``, berisi model + processor).

    Tahan putus runtime (Colab): checkpoint disimpan tiap ``cfg.eval_steps`` di ``<run>/checkpoints``. Jalankan fungsi ini
    lagi dengan ``cfg`` yang SAMA dan training dilanjutkan dari checkpoint terakhir.
    ``cfg.extra["limit"] = N`` memakai N segmen pertama saja (smoke test). ``cfg.extra["gradient_checkpointing"]`` = True
    bila VRAM kurang. ``cfg.extra["freeze_transformer_steps"] = N`` melatih ``lm_head`` saja selama N step pertama
    (untuk wav2vec2-base yang macet di keluaran blank). ``cfg.extra["speed_perturb"] = [0.9, 1.0, 1.1]`` mengaktifkan
    ``SpeedPerturb`` pada data training. ``cfg.extra["spelling_map"] = spelling.MAP_FILE`` menyamakan ejaan label
    training DAN skoring validation ke ejaan K7 (WER-nya tidak sebanding dengan run tanpa penyamaan).
    ``cfg.extra["raw_text"] = True``: label dan vocabulary dari transkrip asli tanpa normalisasi (pembanding).
    ``<run>/log_history.json`` mencatat ``train_seconds_total`` (waktu training semua sesi, termasuk sebelum resume)
    dan ``sessions`` (per sesi: rentang step, detik, nama GPU, VRAM total, dan VRAM puncak).
    """
    import torch
    from transformers import Trainer, TrainingArguments, set_seed

    set_seed(cfg.seed)
    run = paths.run_dir(cfg.exp_id)
    ckpt_dir = run / "checkpoints"
    cfg.save(run / "config.json")

    limit = cfg.extra.get("limit")
    sets = {s: data.load_manifest(paths, s) for s in ("train", "val")}  # test TIDAK dipakai di sini
    vocab_json = None
    if cfg.extra.get("raw_text"):
        # WER validation tetap resmi karena compute_metrics menormalisasi referensi dan prediksi. Karakter val yang
        # tidak ada di train menjadi [UNK] (di korpus ini hanya '"' dan satu angka), pengaruhnya paling banyak 1 kata.
        sets = {s: raw_labels(df) for s, df in sets.items()}
        vocab_json = run / "vocab_raw.json"
        save_vocab(build_vocab(sets["train"].text_norm), vocab_json)  # vocab dari train saja
    else:
        sets["val"] = official_labels(sets["val"])
    processor = model.build_processor(paths, cfg.checkpoint, vocab_json)
    spelling_map = None
    if cfg.extra.get("spelling_map"):  # path relatif root repo, mis. spelling.MAP_FILE
        import spelling

        spelling_map = spelling.load_map(paths.root / cfg.extra["spelling_map"])
    train_ds, val_ds = (prepare_dataset(df.head(limit) if limit else df, paths, processor, cfg, spelling_map)
                        for df in sets.values())
    if cfg.extra.get("speed_perturb"):
        train_ds = SpeedPerturb(train_ds, cfg.extra["speed_perturb"])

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
    last = last_complete_checkpoint(ckpt_dir)
    if last:
        print("Melanjutkan dari", last)
    timer = train_time_callback(int(Path(last).name.split("-")[1]) if last else 0, previous_sessions(last))
    callbacks = [timer]
    freeze = cfg.extra.get("freeze_transformer_steps", 0)
    if freeze:
        callbacks.append(freeze_encoder_callback(net, freeze))
    trainer = Trainer(
        model=net, args=args, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=model.DataCollatorCTCWithPadding(processor),
        compute_metrics=make_compute_metrics(processor, spelling_map), processing_class=processor,
        callbacks=callbacks,
    )
    t0 = time.time()
    trainer.train(resume_from_checkpoint=last)

    best = run / "best"
    trainer.save_model(str(best))
    processor.save_pretrained(str(best))
    sessions = timer.sessions(trainer.state)
    (run / "log_history.json").write_text(json.dumps(
        {"train_seconds_this_session": round(time.time() - t0),
         "train_seconds_total": total_seconds(sessions),  # None bila ada sesi lama yang waktunya tidak tercatat
         "sessions": sessions,
         "log_history": trainer.state.log_history}, indent=1))
    return best
