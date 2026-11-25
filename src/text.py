"""Preprocessing teks: normalisasi transkrip dan vocabulary karakter untuk tokenizer CTC.  [Anggota 1]

Dua fungsi:
  - ``normalize``              : referensi dan prediksi sebelum menghitung WER/CER (metrics.py). Skor RESMI.
  - ``normalize_for_training`` : ``normalize`` + buang disfluency. Dipakai untuk kolom ``text_norm`` di manifest,
                                 yaitu label CTC, teks LM, dan kamus ejaan. TIDAK dipakai untuk skoring.

Disfluency yang dibuang dari label training (keputusan K7, tidak mengubah skoring sehingga tidak perlu
persetujuan K3; KESEPAKATAN poin 5 "kode pelatihan boleh berbeda"):
  - filler/jeda ragu : ee, eee, eh, eeh, ehm, hmm, mm, mmm, ah, aah
  - tawa             : hehe, haha, wkwk
Tidak dibuang: "oh" (penanda wacana yang bermakna), "e" tunggal (umumnya akhiran -e yang ditulis terpisah,
mis. "wong e"), dan kata ulang ("wong wong"), karena tidak bisa dibedakan otomatis dari kata yang sah.

Aturan dari KESEPAKATAN.md poin 3 (wajib, sama dengan K3):
  1. huruf kecil semua
  2. tanda hubung -> spasi                 ("kanca-kanca" -> "kanca kanca")
  3. tanda baca lain dihapus, kecuali apostrof
  4. angka ditulis sebagai kata             ("2" -> "loro")
  5. spasi ganda dirapikan

Aturan tambahan (belum tertulis di KESEPAKATAN, PERLU DIKONFIRMASI ke K3; bisa dimatikan lewat argumen):
  a. penanda non-ujaran dalam kurung siku dihapus  ("[tertawa]", "[berdeham]")
     -> tanpa ini, aturan 3 hanya menghapus kurungnya dan kata "tertawa" ikut jadi referensi.
  b. diakritik dilebur ke huruf dasar               ("saliyané" -> "saliyane")
     -> é/è hanya dipakai di sebagian transkrip K7; tanpa ini kata yang sama punya dua ejaan.
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable

WORD_DELIMITER = "|"
UNK_TOKEN = "[UNK]"
PAD_TOKEN = "[PAD]"  # dipakai juga sebagai blank CTC

_EVENT_MARKER = re.compile(r"\[[^\]]*\]|<[^>]*>")
_HYPHENS = re.compile(r"[-‐-―]")
_APOSTROPHES = re.compile(r"[‘’ʼ`´]")
_LETTER_DIGIT = re.compile(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])")  # "L2" -> "L 2"
_NUMBER = re.compile(r"\d+")
_NOT_ALLOWED = re.compile(r"[^\w' ]|_")  # setelah langkah di atas: sisakan huruf, angka, apostrof, spasi
_SPACES = re.compile(r"\s+")

# ---------------------------------------------------------------------------
# Angka -> kata (bahasa Jawa ngoko, ejaan baku)
# ---------------------------------------------------------------------------
_ONES = ["nol", "siji", "loro", "telu", "papat", "lima", "enem", "pitu", "wolu", "sanga"]
_TEENS = ["sepuluh", "sewelas", "rolas", "telulas", "patbelas", "limalas",
          "nembelas", "pitulas", "wolulas", "sangalas"]
_LIKUR = {21: "selikur", 22: "rolikur", 23: "telulikur", 24: "patlikur", 25: "selawe",
          26: "nemlikur", 27: "pitulikur", 28: "wolulikur", 29: "sangalikur"}
_PREFIX = {2: "rong", 3: "telung", 4: "patang", 5: "limang", 6: "nem", 7: "pitung", 8: "wolung", 9: "sangang"}


def _join(*parts: str) -> str:
    return " ".join(p for p in parts if p)


def number_to_words(n: int) -> str:
    """Angka 0-9999 ke kata bahasa Jawa ngoko; angka lebih besar dibaca per digit.

    Ejaan lisan bisa berbeda per dialek (mis. K3 menulis "ronglikur"); itu bahan analisis kesalahan,
    bukan urusan fungsi ini.
    """
    if n < 10:
        return _ONES[n]
    if n < 20:
        return _TEENS[n - 10]
    if n == 20:
        return "rong puluh"
    if n < 30:
        return _LIKUR[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        head = {5: "seket", 6: "sewidak"}.get(tens, f"{_PREFIX[tens]} puluh")
        return _join(head, _ONES[ones] if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        head = "satus" if hundreds == 1 else f"{_PREFIX[hundreds]} atus"
        return _join(head, number_to_words(rest) if rest else "")
    if n < 10000:
        thousands, rest = divmod(n, 1000)
        head = "sewu" if thousands == 1 else f"{_PREFIX[thousands]} ewu"
        return _join(head, number_to_words(rest) if rest else "")
    return " ".join(_ONES[int(d)] for d in str(n))


# ---------------------------------------------------------------------------
# Normalisasi
# ---------------------------------------------------------------------------
def _fold_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize(text: str, *, drop_event_markers: bool = True, fold_diacritics: bool = True) -> str:
    """Normalisasi transkrip untuk training CTC dan skoring WER/CER (lihat docstring modul)."""
    if text is None:
        return ""
    t = unicodedata.normalize("NFC", str(text))
    if drop_event_markers:
        t = _EVENT_MARKER.sub(" ", t)                      # tambahan a
    t = t.lower()                                          # aturan 1
    t = _HYPHENS.sub(" ", t)                               # aturan 2
    t = _APOSTROPHES.sub("'", t)                           # apostrof seragam sebelum aturan 3
    t = _LETTER_DIGIT.sub(" ", t)
    t = _NUMBER.sub(lambda m: f" {number_to_words(int(m.group()))} ", t)  # aturan 4
    if fold_diacritics:
        t = _fold_diacritics(t)                            # tambahan b
    t = _NOT_ALLOWED.sub(" ", t)                           # aturan 3 (diganti spasi lalu dirapikan)
    t = _SPACES.sub(" ", t).strip()                        # aturan 5
    t = re.sub(r"(?:(?<=\s)|^)'+|'+(?=\s|$)", "", t)       # apostrof yang berdiri sendiri bukan ejaan
    return _SPACES.sub(" ", t).strip()


# ---------------------------------------------------------------------------
# Disfluency (hanya untuk label training)
# ---------------------------------------------------------------------------
DISFLUENCY = re.compile(
    r"^(?:"
    r"e{2,}h*|e+h+|e+h*m+|h+m+|m{2,}|a+h+"   # filler/jeda ragu: ee eee eh eeh ehm hmm mm mmm ah aah
    r"|he(?:he)+h*|ha(?:ha)+|wk(?:wk)*"      # tawa: hehe haha wkwk
    r")$"
)


def strip_disfluencies(text_norm: str) -> str:
    """Buang kata disfluency (lihat ``DISFLUENCY``) dari teks yang SUDAH dinormalisasi."""
    return " ".join(w for w in text_norm.split() if not DISFLUENCY.match(w))


def normalize_for_training(text: str) -> str:
    """Label training (kolom ``text_norm``): ``normalize`` lalu buang disfluency. Jangan dipakai untuk skoring."""
    return strip_disfluencies(normalize(text))


# ---------------------------------------------------------------------------
# Vocabulary karakter
# ---------------------------------------------------------------------------
def char_counts(texts: Iterable[str]) -> Counter:
    """Frekuensi karakter (spasi ditulis sebagai '|') dari teks yang SUDAH dinormalisasi."""
    counts: Counter = Counter()
    for t in texts:
        counts.update(t.replace(" ", WORD_DELIMITER))
    return counts


BASE_ALPHABET = "abcdefghijklmnopqrstuvwxyz"


def build_vocab(train_texts: Iterable[str], base_chars: str = BASE_ALPHABET) -> dict[str, int]:
    """Vocabulary karakter untuk Wav2Vec2CTCTokenizer: alfabet a-z + karakter yang muncul di split train.

    Alfabet dimasukkan selalu (bukan kebocoran data: himpunannya diketahui sebelum melihat data), supaya huruf
    yang kebetulan tidak ada di train (mis. "q") tidak menjadi [UNK] di val/test. Karakter lain hanya dari train.
    Hasil: {"[PAD]": 0, "[UNK]": 1, "'": .., "a": .., ..., "|": ..}. [PAD] di indeks 0 dipakai sebagai blank CTC.
    """
    chars = sorted(set(char_counts(train_texts)) | set(base_chars))
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for ch in chars:
        vocab.setdefault(ch, len(vocab))
    return vocab


def oov_chars(texts: Iterable[str], vocab: dict[str, int]) -> Counter:
    """Karakter di ``texts`` (sudah dinormalisasi) yang tidak ada di vocab, beserta frekuensinya."""
    return Counter({ch: n for ch, n in char_counts(texts).items() if ch not in vocab})


def save_vocab(vocab: dict[str, int], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")


def load_vocab(path: str | Path) -> dict[str, int]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
