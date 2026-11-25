# Sumber Korpus

Folder `corpus/` adalah salinan dari repositori korpus bersama K7 dan K3, **ditambah tiga perbaikan anotasi K7**
yang sedang diajukan ke repositori bersama (lihat "Perubahan lokal"). Jangan mengedit isi folder ini langsung:
perbaikan data diajukan lewat pull request ke repositori bersama, lalu disalin ulang ke sini.

| | |
|---|---|
| Repositori | https://github.com/shanlie20/Korpus_Bahasa_Jawa_wav2vec |
| Commit yang disalin | `264ae5980bbf5979e25d20b29717ddee161fe7c2` |
| Tanggal salin | 2026-11-25 (penyesuaian ejaan transkrip K3 ke konvensi K7, lihat `lexicon/README.md`) |
| Isi | `data/` (audio, metadata.csv, split.csv), `annotation/`, `lexicon/`, `KESEPAKATAN.md`, `README.md` |

Catatan: README korpus menulis folder audio sebagai `audio/`, tetapi lokasi sebenarnya `data/audio/`.
Kolom `path` di `metadata.csv` relatif terhadap `data/`.

## Perubahan lokal

Perbaikan anotasi K7 berikut ditemukan saat pemeriksaan data dan dikonfirmasi dengan mendengarkan audio.
Perbaikan ini sudah diajukan ke repositori bersama lewat branch `fix/k7-anotasi` (commit `05fb6b9`) dan menunggu
di-merge. Sampai saat itu, `corpus/annotation/K7_annotation.csv` di repo ini berbeda tiga baris dari `main`
repositori bersama. Setelah di-merge, salin ulang korpus dan hapus bagian ini.

| File | Segmen | Sebelum | Sesudah | Alasan |
|---|---|---|---|---|
| `S01_T07_002.wav` | 9 | `end` 52,12 | `end` 54,12 | segmen 0,14 detik untuk 6 kata (Shan, commit `60779de`) |
| `S08_T06_002.wav` | 2 | teks diakhiri "… awak dewe sinau, bareng karo praktek langsung. dadi ketoke gak enek sing sinau tenanan maca wuku, terus" | teks berakhir di "… awak dewe sinau," | kalimat seg 3 tersalin dobel ke seg 2 |
| `S09_T06_001.wav` | 2 | `end` 18,55 | `end` 28,55 | salah ketik; 10 detik bicara sebelumnya tidak berlabel |

Akibatnya test berisi 374 segmen (segmen `S01_T07_002` seg 9 tidak lagi dibuang). Bila skor dibandingkan
dengan K3, sebutkan perbedaan ini.

## Cara memperbarui salinan

```bash
# dari folder yang berisi kedua repo
cd Korpus_Bahasa_Jawa_wav2vec && git pull && cd ..
rm -rf ASR_Bahasa_Jawa_wav2vec2/corpus/data ASR_Bahasa_Jawa_wav2vec2/corpus/annotation ASR_Bahasa_Jawa_wav2vec2/corpus/lexicon
cp -r Korpus_Bahasa_Jawa_wav2vec/{data,annotation,lexicon,KESEPAKATAN.md,README.md} ASR_Bahasa_Jawa_wav2vec2/corpus/
git -C Korpus_Bahasa_Jawa_wav2vec rev-parse HEAD   # tulis hash ini ke tabel di atas
```

**Penting:** salin ulang hanya setelah `fix/k7-anotasi` di-merge ke `main` repositori bersama. Kalau disalin
sebelumnya, tiga perbaikan di "Perubahan lokal" akan tertimpa dan hilang.

Setelah memperbarui, jalankan ulang bagian 1 dan 2 di `main.ipynb` agar manifest, vocab,
dan laporan pemeriksaan data dibuat ulang. Hash commit di tabel ini ikut tercatat di
`data/manifests/manifest_info.json`.
