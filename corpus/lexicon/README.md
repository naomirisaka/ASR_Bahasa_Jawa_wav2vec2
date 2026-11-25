# Penyesuaian Ejaan Transkrip K3

Transkrip K3 semula banyak menulis huruf "o" sesuai pelafalan (`koyo`, `opo`, `soko`), sedangkan transkrip K7 memakai ejaan baku bahasa Jawa (`kaya`, `apa`, `saka`). Agar korpus gabungan konsisten, ejaan K3 disesuaikan dengan konvensi K7. Transkrip K7 tidak diubah.

`k3_spelling_map.csv` berisi daftar kata yang ditinjau anggota K3. Hanya baris dengan `keputusan` berikut yang diterapkan ke `annotation/K3_annotation.csv`:

| `keputusan` | Arti |
|---|---|
| `ya` | `kata_k3` diganti `usulan` |
| `ganti:<kata>` | `kata_k3` diganti `<kata>` |
| `tidak` atau kosong | tidak diubah |

## Ringkasan perubahan

- 131 kata dipetakan, 542 dari 681 segmen K3 berubah (±11% token K3).
- Contoh: `yo → ya`, `koyo → kaya`, `opo → apa`, `soko → saka`, `konco → kanca`, `iso → isa`, `dewe → dhewe`, `podo → padha`.
- Kata yang berbeda arti, bukan sekadar beda ejaan, dibiarkan, misalnya `loro` (dua) dan `lara` (sakit), `ojok`, `kon`, `dolan`. Alasannya dicatat di kolom `catatan_reviewer`.
- Hanya kata di kolom `transcript_result` yang berubah. Kolom lain, huruf kapital di awal kata (`Suroboyo` → `Surabaya`), dan tanda baca tidak berubah.

Transkrip sebelum penyesuaian tetap tersedia di riwayat git. Script pembuat kandidat dan penerap tabel ada di repositori kelompok K3 (`utils/spelling_candidates.py` dan `utils/apply_spelling_map.py`).
