# Pembagian Data

Bahan laporan Bab 2.3 dan Lampiran C. Angka di bawah dihitung dari manifest
(`data/manifests/`, korpus commit `264ae59` + 3 perbaikan lokal, lihat `corpus/SOURCE.md`) setelah filter segmen. Tabel per penutur yang selalu
mutakhir ada di `data/reports/speakers.csv`.

## Strategi

- **Speaker-independent, split tetap** dari `corpus/data/split.csv`, disepakati bersama K3 (KESEPAKATAN poin 2):
  12 penutur train, 4 validation, 4 test. Tidak ada penutur yang muncul di lebih dari satu set (dicek di `data.check_files`).
- Setiap set berisi penutur K7 dan K3 dengan jumlah yang seimbang (train 6+6, val 2+2, test 2+2).
- **Unit data adalah segmen per ujaran** yang dipotong sesuai `start`/`end` annotation. Pemotongan dilakukan
  setelah split, sehingga semua segmen dari satu penutur tetap berada di set yang sama.
- Validation dipakai untuk memantau training dan memilih checkpoint/konfigurasi. **Test hanya dipakai untuk evaluasi akhir.**

### Mengapa split tetap, bukan n-fold cross validation

Kelompok memutuskan **tidak memakai 5-fold** dan menjalankan semua eksperimen pada satu split tetap, dengan alasan:

1. **Komparabilitas dengan K3.** Split tetap disepakati bersama, sehingga kedua kelompok diuji pada penutur test yang sama.
2. **Komputasi terbatas.** Satu kali fine-tuning XLS-R 300M membutuhkan beberapa jam GPU. Dengan 5-fold, setiap
   konfigurasi harus dilatih 5 kali. Waktu yang ada lebih bermanfaat untuk variasi eksperimen (perbandingan checkpoint,
   learning rate, jumlah epoch) daripada mengulang satu konfigurasi.
3. **Kelemahan test yang kecil ditangani lewat analisis.** Selain skor total, WER/CER dilaporkan per penutur dan
   per dialek, sehingga terlihat seberapa besar skor bergantung pada penutur tertentu.

Konsekuensinya, skor test adalah estimasi dari 4 penutur saja dan tidak disertai rentang variasi antar-fold
(lihat Keterbatasan).

## Ringkasan

| Set | Penutur | File | Segmen | Durasi (jam) |
|---|---|---|---|---|
| train | 12 | 200 | 852 | 1,91 |
| val | 4 | 61 | 280 | 0,70 |
| test | 4 | 66 | 374 | 0,69 |

Seluruh 1.506 segmen annotation dipakai. Sejak korpus `264ae59`, transkrip K3 memakai ejaan yang disamakan
dengan konvensi K7 (`koyo` → `kaya`, `opo` → `apa`, dan seterusnya; lihat `corpus/lexicon/README.md`). Ini mengubah
146 dari 374 referensi test (±5,9% kata), sehingga skor test sebelum dan sesudah pembaruan ini tidak bisa
dibandingkan langsung.

## Penutur per set

| Set | Penutur | Kelompok | Gender | Dialek | Segmen | Menit |
|---|---|---|---|---|---|---|
| train | K3_S03 | K3 | M | Arekan | 56 | 9,2 |
| train | K3_S04 | K3 | M | Semarangan | 66 | 9,8 |
| train | K3_S05 | K3 | M | Arekan | 64 | 7,7 |
| train | K3_S08 | K3 | F | Semarangan | 72 | 11,1 |
| train | K3_S09 | K3 | F | Arekan | 86 | 9,0 |
| train | K3_S10 | K3 | F | Arekan | 49 | 7,2 |
| train | K7_S03 | K7 | F | Jawa (dialek tidak dicatat) | 97 | 10,2 |
| train | K7_S05 | K7 | M | Surakarta-Yogyakarta | 86 | 8,6 |
| train | K7_S06 | K7 | M | Surakarta-Yogyakarta | 102 | 12,7 |
| train | K7_S07 | K7 | M | Jawa (dialek tidak dicatat) | 55 | 9,5 |
| train | K7_S08 | K7 | F | Jawa Timur | 59 | 9,0 |
| train | K7_S10 | K7 | F | Surakarta-Yogyakarta | 60 | 10,9 |
| val | K3_S02 | K3 | M | Semarangan | 68 | 11,3 |
| val | K3_S07 | K3 | F | Semarangan | 41 | 5,9 |
| val | K7_S04 | K7 | M | Surakarta-Yogyakarta | 102 | 12,7 |
| val | K7_S09 | K7 | F | Surakarta-Yogyakarta | 69 | 12,3 |
| test | K3_S01 | K3 | M | Arekan | 113 | 11,6 |
| test | K3_S06 | K3 | F | Mataraman | 66 | 7,2 |
| test | K7_S01 | K7 | F | Surakarta-Yogyakarta | 112 | 10,6 |
| test | K7_S02 | K7 | M | Surakarta-Yogyakarta | 83 | 11,8 |

## Keterbatasan

- **Hanya 4 penutur test** (±41 menit), sehingga skor test sangat dipengaruhi karakter individu penutur. Karena tidak
  memakai cross validation, tidak ada rentang variasi skor antar-fold; sebagai gantinya laporkan skor per penutur di
  samping skor total.
- **Dialek Mataraman hanya ada di test** (K3_S06), tidak pernah dilihat saat training. Kesalahan pada penutur ini
  sebagian bisa disebabkan dialek yang belum dikenal model, bukan murni kualitas model. Sebaliknya, **Jawa Timur
  hanya ada di train** (K7_S08).
- Validation hanya berisi dialek Semarangan dan Surakarta-Yogyakarta. Pemilihan checkpoint lewat validation
  belum mencerminkan dialek Arekan dan Mataraman yang ada di test.
- Dua penutur K7 di train (S03, S07) dialeknya tidak dicatat dan kemampuan bahasa Jawanya terbatas menurut metadata.
- Total data ±3,3 jam setelah filter. Ini termasuk kategori *low-resource* untuk fine-tuning ASR.
