"""Decoding CTC dengan beam search + model bahasa n-gram (KenLM).

Greedy CTC memilih karakter per frame tanpa tahu kata mana yang wajar, sehingga sering salah satu-dua huruf
(``kuwi`` -> ``kui``). Model bahasa n-gram memberi skor pada urutan kata saat beam search (shallow fusion):
    skor = log P_ctc(teks | audio) + alpha * log P_lm(teks) + beta * jumlah_kata

Aturan data (KESEPAKATAN poin 2, spesifikasi 4.A):
    - teks LM hanya dari transkrip TRAINING (+ teks luar opsional), tidak pernah validation/test;
    - alpha, beta, dan pilihan LM dipilih dengan WER validation (``tune``); test dievaluasi sekali dengan pilihan itu.

Referensi (cantumkan di laporan):
    - pyctcdecode 0.5.0, Kensho Technologies, https://github.com/kensho-technologies/pyctcdecode
    - KenLM (Heafield, 2011), https://github.com/kpu/kenlm : ``lmplz`` (modified Kneser-Ney) untuk membuat ARPA
    - Alur mengikuti P. von Platen (2022), "Boosting Wav2Vec2 with n-grams in Transformers",
      https://huggingface.co/blog/wav2vec2-with-ngram (termasuk perbaikan token ``</s>`` di ``add_end_token``)
"""
from __future__ import annotations

import multiprocessing
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import data
from structs import Paths, Prediction
from text import normalize


def write_lm_text(paths: Paths, out_file, extra_lines=()) -> int:
    """Tulis teks LM, satu kalimat per baris: ``text_norm`` training + ``extra_lines`` (teks luar, dinormalisasi dan
    dibatasi ke huruf a-z yang bisa dikeluarkan model). Return jumlah baris."""
    lines = [t for t in data.load_manifest(paths, "train").text_norm.dropna() if t]
    for x in extra_lines:
        t = " ".join(re.sub(r"[^a-z ]", " ", normalize(x)).split())
        if t:
            lines.append(t)
    Path(out_file).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def add_end_token(arpa_file) -> bool:
    """Tambahkan unigram ``</s>`` bila tidak ada di ARPA (dibutuhkan pyctcdecode). Return True bila file diubah."""
    path = Path(arpa_file)
    lines = path.read_text(encoding="utf-8").split("\n")
    word = lambda line: line.split("\t")[1] if line.count("\t") >= 1 else None
    if any(word(x) == "</s>" for x in lines):
        return False
    i = next(i for i, x in enumerate(lines) if x.startswith("ngram 1="))
    lines[i] = f"ngram 1={int(lines[i].split('=')[1]) + 1}"
    j = next(j for j, x in enumerate(lines) if word(x) == "<s>")
    lines.insert(j + 1, lines[j].replace("<s>", "</s>"))
    path.write_text("\n".join(lines), encoding="utf-8")
    return True


def train_kenlm(text_file, arpa_file, order: int = 3, lmplz: str = "kenlm/build/bin/lmplz") -> Path:
    """Latih n-gram ``order`` dengan ``lmplz`` KenLM. ``--discount_fallback`` perlu karena teksnya kecil
    (±14 ribu kata), sehingga statistik diskon Kneser-Ney tidak bisa dihitung dari data saja."""
    with open(text_file, "rb") as src, open(arpa_file, "wb") as dst:
        subprocess.run([lmplz, "-o", str(order), "--discount_fallback"], stdin=src, stdout=dst, check=True)
    add_end_token(arpa_file)
    return Path(arpa_file)


def build_decoder(processor, arpa=None, alpha: float = 0.5, beta: float = 1.0):
    """Beam search decoder pyctcdecode dengan label sesuai urutan id tokenizer. ``[PAD]`` dibaca sebagai blank CTC,
    ``|`` sebagai spasi, ``[UNK]`` sebagai token tak dikenal. Tanpa ``arpa``: beam search tanpa LM."""
    from pyctcdecode import build_ctcdecoder

    vocab = processor.tokenizer.get_vocab()
    return build_ctcdecoder(sorted(vocab, key=vocab.get), kenlm_model_path=str(arpa) if arpa else None,
                            alpha=alpha, beta=beta)


def decode_all(decoder, log_probs: list[np.ndarray], beam_width: int = 64) -> list[str]:
    """Decode banyak segmen. Memakai beberapa proses CPU bila tersedia (``fork``, Linux/Colab)."""
    if "fork" in multiprocessing.get_all_start_methods():
        with multiprocessing.get_context("fork").Pool() as pool:
            return [t.strip() for t in decoder.decode_batch(pool, log_probs, beam_width=beam_width)]
    return [decoder.decode(lp, beam_width=beam_width).strip() for lp in log_probs]


def tune(decoder, log_probs: list[np.ndarray], df: pd.DataFrame, alphas=(0.3, 0.5, 0.7, 1.0),
         betas=(0.0, 1.0, 2.0), beam_width: int = 64) -> pd.DataFrame:
    """WER/CER (``metrics.corpus_scores``) untuk setiap pasangan alpha-beta. ``df`` dan ``log_probs`` harus dari split
    VALIDATION dengan urutan yang sama (``infer.predict_log_probs``). Diurutkan dari WER terbaik."""
    import metrics

    rows = []
    for a in alphas:
        for b in betas:
            decoder.reset_params(alpha=a, beta=b)
            hyps = decode_all(decoder, log_probs, beam_width)
            preds = [Prediction(utt_id=u, reference=r, hypothesis=h) for u, r, h in zip(df.utt_id, df.text, hyps)]
            res = metrics.corpus_scores(preds)
            rows.append({"alpha": a, "beta": b, "wer": res.wer, "cer": res.cer})
    return pd.DataFrame(rows).sort_values("wer").reset_index(drop=True)
