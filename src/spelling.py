"""Penyamaan ejaan K3 ke ejaan K7 (eksperimen pembanding, BUKAN aturan skoring bersama).

ARSIP: sejak korpus ``264ae59`` ejaan K3 sudah disamakan di sumbernya (``corpus/lexicon``). Modul dan
``data/spelling_k3_to_k7.csv`` disimpan hanya untuk run lama ``xlsr300m_e60_ejaan``; jangan bangun ulang kamusnya.

K3 umumnya menulis sesuai bunyi (``opo``, ``iso``, ``koyo``, ``dewe``), K7 memakai ejaan Latin Jawa baku yang sudah
divalidasi penutur asli (``apa``, ``isa``, ``kaya``, ``dhewe``). Akibatnya kata yang sama punya dua ejaan di data, dan
model dihukum walau ucapannya benar. Modul ini membuat kamus ejaan K3 -> K7 lalu menerapkannya ke target training
dan/atau ke referensi + prediksi saat skoring, supaya hasilnya bisa dibandingkan dengan versi tanpa penyamaan.

Yang disamakan hanya EJAAN kata yang sama. Kata dialek yang memang berbeda (``onok``/``ana``, ``iku``/``kuwi``,
``gak``/``ora``, ``ambek``/``karo``, ``arek``/``bocah``) tidak diubah: itu yang diucapkan penutur, dan mengubahnya
membuat transkrip tidak sesuai audio.

Cara membangun kamus (``build_map``), hanya dari split train + val:
    1. kandidat otomatis: kata K3 w yang menjadi kata K7 v lewat ganti ``o`` -> ``a`` (sebagian posisi) dan/atau
       ``d``/``t`` -> ``dh``/``th``, atau w = dua kata K7 yang sering berurutan; v muncul >= 2 kali di K7 dan lebih sering
       daripada w di K7;
    2. ``REJECTED``: kandidat yang ternyata kata berbeda, dibuang (diperiksa manual);
    3. ``MANUAL``: pasangan yang tidak tertangkap aturan.
File asli di ``corpus/annotation`` tidak diubah (KESEPAKATAN poin 3 dan 7). Skor resmi tetap memakai ``text.normalize``.
"""
from __future__ import annotations

import itertools
from collections import Counter
from pathlib import Path

import pandas as pd

import data
from structs import Paths, Prediction
from text import normalize

MAP_FILE = "data/spelling_k3_to_k7.csv"

REJECTED = {  # kandidat otomatis yang sebenarnya kata berbeda
    ("onok", "anak"): "onok = ada (dialek Arekan), anak = anak",
    ("tok", "tak"): "tok/thok = saja, tak = aku/ku",
    ("koe", "kae"): "koe = kamu, kae = itu",
    ("enom", "enam"): "enom = muda, enam = angka (bahasa Indonesia)",
    ("jogo", "jago"): "jogo = jaga, jago = jagoan/ayam jantan",
    ("dota", "data"): "Dota = nama permainan",
}
MANUAL = {  # tidak tertangkap aturan o->a / d->dh; dipilih dari kandidat longgar (K7 >= 1x), kata dialek/leksikal tidak dimasukkan
    ("kui", "kuwi"): "K7 menulis kuwi (202x) jauh lebih sering daripada kui (31x)",
    # o -> a, bentuk a ada di K7 (hanya 1x sehingga lolos aturan otomatis)
    ("tuwoku", "tuwaku"): "o->a", ("kenopo", "kenapa"): "o->a", ("boso", "basa"): "o->a",
    ("menungso", "menungsa"): "o->a", ("dowo", "dawa"): "o->a", ("sengojo", "sengaja"): "o->a",
    ("singaja", "sengaja"): "i->e (salah eja)", ("mugo", "muga"): "o->a",
    # o -> a, bentuk a hanya ada di K3 sendiri (K3 tidak konsisten: budaya 15x vs budoyo 4x)
    ("budoyo", "budaya"): "o->a; K3 sendiri lebih sering menulis budaya", ("ngeroso", "ngerasa"): "o->a",
    # d -> dh
    ("medok", "medhok"): "d->dh", ("padet", "padhet"): "d->dh",
    # konsonan ganda dan huruf yang dipanjangkan (ejaan, bukan ucapan lain)
    ("pokokke", "pokoke"): "konsonan ganda", ("ketokke", "ketoke"): "konsonan ganda", ("akhhire", "akhire"): "salah ketik",
    ("yaa", "ya"): "huruf dipanjangkan", ("kuwii", "kuwi"): "huruf dipanjangkan", ("okee", "oke"): "huruf dipanjangkan",
    ("eeh", "eh"): "huruf dipanjangkan", ("eehh", "eh"): "huruf dipanjangkan", ("aah", "ah"): "huruf dipanjangkan",
    ("ambee", "ambe"): "huruf dipanjangkan",
}


def _variants(w: str) -> set[str]:
    """Ejaan K7 yang mungkin untuk kata K3 ``w``: o -> a di sebagian posisi, lalu d/t -> dh/th."""
    out = {w}
    o_pos = [i for i, c in enumerate(w) if c == "o"]
    for r in range(1, len(o_pos) + 1):
        for sub in itertools.combinations(o_pos, r):
            out.add("".join("a" if i in sub else c for i, c in enumerate(w)))
    for v in list(out):
        for i, c in enumerate(v):
            if c in "dt" and v[i + 1:i + 2] != "h":
                out.add(v[:i + 1] + "h" + v[i + 1:])
    out.discard(w)
    return out


def build_map(paths: Paths) -> pd.DataFrame:
    """Kamus K3 -> K7 dari split train + val (test tidak dipakai). Kolom ``dipakai`` False untuk kandidat yang ditolak."""
    df = pd.concat([data.load_manifest(paths, s) for s in ("train", "val")])
    count = {k: Counter(w for t in g.text_norm.dropna() for w in t.split()) for k, g in df.groupby("kelompok")}
    k7, k3 = count["K7"], count["K3"]
    bigram7 = Counter(b for t in df[df.kelompok == "K7"].text_norm.dropna() for b in zip(t.split(), t.split()[1:]))

    rows = []
    for w, n in k3.items():
        for v in _variants(w):
            if k7[v] >= 2 and k7[w] < k7[v]:
                rows.append((w, v, "o->a / d,t->dh,th", n, k7[w], k7[v]))
        if not k7[w]:
            for i in range(2, len(w) - 1):
                if bigram7[(w[:i], w[i:])] >= 2:
                    rows.append((w, f"{w[:i]} {w[i:]}", "dipisah seperti K7", n, 0, bigram7[(w[:i], w[i:])]))
    for (w, v), why in MANUAL.items():
        rows.append((w, v, f"manual: {why}", k3[w], k7[w], k7[v]))
    out = pd.DataFrame(rows, columns=["k3", "k7", "aturan", "n_k3", "n_k7_bentuk_k3", "n_k7_bentuk_k7"])
    out["dipakai"] = [(w, v) not in REJECTED for w, v in zip(out.k3, out.k7)]
    out["alasan_ditolak"] = [REJECTED.get((w, v), "") for w, v in zip(out.k3, out.k7)]
    out = out.sort_values(["dipakai", "n_k3"], ascending=[False, False]).reset_index(drop=True)
    used = out[out.dipakai]
    assert used.k3.is_unique, used[used.k3.duplicated(keep=False)]  # satu kata K3 -> satu ejaan K7
    return out


def load_map(path) -> dict[str, str]:
    """Kamus ``{kata K3: ejaan K7}`` dari CSV ``build_map`` (hanya baris ``dipakai``)."""
    df = pd.read_csv(path)
    df = df[df.dipakai]
    mapping = dict(zip(df.k3, df.k7))
    chained = {v for v in mapping.values() for w in v.split() if w in mapping}
    assert not chained, f"ejaan K7 juga menjadi kunci (hasil tidak stabil): {chained}"
    return mapping


def harmonize(text_norm: str, mapping: dict[str, str]) -> str:
    """Ganti tiap kata ``text_norm`` (sudah ``text.normalize``) dengan ejaan K7 bila ada di ``mapping``."""
    return " ".join(mapping.get(w, w) for w in text_norm.split())


def harmonize_predictions(preds: list[Prediction], mapping: dict[str, str]) -> list[Prediction]:
    """Referensi dan prediksi dinormalisasi lalu disamakan ejaannya, siap untuk ``metrics.corpus_scores``."""
    return [Prediction(utt_id=p.utt_id, reference=harmonize(normalize(p.reference), mapping),
                       hypothesis=harmonize(normalize(p.hypothesis), mapping)) for p in preds]


def save_map(paths: Paths) -> Path:
    path = paths.root / MAP_FILE
    build_map(paths).to_csv(path, index=False)
    return path
