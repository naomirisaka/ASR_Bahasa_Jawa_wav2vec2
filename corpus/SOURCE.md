# Sumber Korpus

Folder `corpus/` adalah **salinan persis** dari repositori korpus bersama K7 dan K3.
Jangan mengedit isi folder ini langsung. Perbaikan data dilakukan di repositori korpus
bersama (lewat persetujuan kedua kelompok, lihat `KESEPAKATAN.md` poin 7), lalu disalin ulang ke sini.

| | |
|---|---|
| Repositori | https://github.com/shanlie20/Korpus_Bahasa_Jawa_wav2vec |
| Commit yang disalin | `859ae209039ab15b8a6824f8d20c92f5f1a016ba` |
| Tanggal salin | 2026-11-18 (diperbarui: perbaikan audio K3/S05 dan nomor segmen K3 S06_T03_004) |
| Isi | `data/` (audio, metadata.csv, split.csv), `annotation/`, `KESEPAKATAN.md`, `README.md` |

Catatan: README korpus menulis folder audio sebagai `audio/`, tetapi lokasi sebenarnya `data/audio/`.
Kolom `path` di `metadata.csv` relatif terhadap `data/`.

## Cara memperbarui salinan

```bash
# dari folder yang berisi kedua repo
cd Korpus_Bahasa_Jawa_wav2vec && git pull && cd ..
rm -rf ASR_Bahasa_Jawa_wav2vec2/corpus/data ASR_Bahasa_Jawa_wav2vec2/corpus/annotation
cp -r Korpus_Bahasa_Jawa_wav2vec/{data,annotation,KESEPAKATAN.md,README.md} ASR_Bahasa_Jawa_wav2vec2/corpus/
git -C Korpus_Bahasa_Jawa_wav2vec rev-parse HEAD   # tulis hash ini ke tabel di atas
```

Setelah memperbarui, jalankan ulang bagian 1 dan 2 di `main.ipynb` agar manifest, vocab,
dan laporan pemeriksaan data dibuat ulang. Hash commit di tabel ini ikut tercatat di
`data/manifests/manifest_info.json`.
