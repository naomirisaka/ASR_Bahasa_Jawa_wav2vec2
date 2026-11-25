"""Pasang perbaikan lokal pada salinan korpus di ``corpus/``.  [Anggota 1]

Perbaikan ini HANYA ada di repo kita, tidak di-push ke repositori korpus bersama (keputusan kelompok,
supaya tidak mengubah data bersama K3). Setiap kali ``corpus/`` disalin ulang dari repositori bersama,
jalankan skrip ini lagi, lalu buat ulang manifest (main.ipynb bagian 1-2):

    python scripts/apply_corpus_fixes.py

Skrip aman dijalankan berulang: perbaikan yang sudah terpasang dilewati. Bila teks aslinya tidak ditemukan
(misalnya sudah diperbaiki di repositori bersama), skrip berhenti dengan pesan agar daftar di bawah dicek ulang.
Daftar yang sama tercatat di ``corpus/SOURCE.md`` bagian "Perubahan lokal".
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (file relatif terhadap corpus/, teks lama, teks baru, keterangan)
FIXES = [
    (
        "annotation/K7_annotation.csv",
        "S01_T07_002.wav,9,51.98,52.12,",
        "S01_T07_002.wav,9,51.98,54.12,",
        "end salah: segmen 0,14 s untuk 6 kata (Shan, commit 60779de)",
    ),
    (
        "annotation/K7_annotation.csv",
        'S08_T06_002.wav,2,16.82,24.35,"cara sinau ne ketoke gak enek, soale ndek arsitektur i, awak dewe sinau, '
        'bareng karo praktek langsung. dadi ketoke gak enek sing sinau tenanan maca wuku, terus"',
        'S08_T06_002.wav,2,16.82,24.35,"cara sinau ne ketoke gak enek, soale ndek arsitektur i, awak dewe sinau,"',
        "teks seg 3 tersalin dobel ke seg 2 (dicek dengar)",
    ),
    (
        "annotation/K7_annotation.csv",
        "S09_T06_001.wav,2,12.52,18.55,",
        "S09_T06_001.wav,2,12.52,28.55,",
        "end salah ketik 18.55 -> 28.55; 10 s bicara tidak berlabel (dicek dengar)",
    ),
]


def apply(corpus: Path) -> int:
    changed = 0
    for rel, old, new, note in FIXES:
        path = corpus / rel
        raw = path.read_bytes()
        old_b, new_b = old.encode("utf-8"), new.encode("utf-8")
        if raw.count(new_b) == 1 and raw.count(old_b) == 0:
            print(f"sudah terpasang : {rel} | {note}")
            continue
        if raw.count(old_b) != 1:
            sys.exit(f"GAGAL: teks lama tidak ditemukan tepat satu kali di {rel} ({note}). "
                     "Mungkin sudah diperbaiki di repositori bersama; cek dan perbarui FIXES.")
        path.write_bytes(raw.replace(old_b, new_b))
        changed += 1
        print(f"dipasang        : {rel} | {note}")
    return changed


if __name__ == "__main__":
    corpus = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "corpus"
    n = apply(corpus)
    print(f"{n} perbaikan baru dipasang, {len(FIXES)} total.")
