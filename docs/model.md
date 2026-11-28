# Model dan Preprocessing Audio

Bahan laporan Bab 3, Bab 4, dan Subbab 5.1, 5.2, 5.4, 5.6 (Anggota 2). Kode: `src/audio.py`, `src/model.py`,
self-check `tests/test_audio_model.py`. Angka audio diukur pada 1.506 segmen manifest dari korpus commit `264ae59` (main.ipynb bagian 3).

---

## Bab 3. Teknik Pemodelan: wav2vec 2.0

### 3.1 Gambaran wav2vec 2.0 dan fine-tuning CTC

wav2vec 2.0 [1] belajar representasi ucapan dari audio **tanpa transkrip** (self-supervised), lalu di-fine-tune
dengan sedikit data bertranskrip. Arsitekturnya terdiri atas tiga bagian:

1. **Feature encoder (CNN)**: 7 lapis konvolusi 1-D yang mengubah waveform mentah menjadi vektor laten 512 dimensi,
   satu vektor per 20 ms audio.
2. **Context network (Transformer)**: memproses seluruh urutan vektor laten sehingga setiap frame memuat konteks
   dari kiri dan kanan.
3. **Modul kuantisasi**: mengubah vektor laten menjadi kode diskret. Hanya dipakai saat pretraining.

Saat **pretraining**, sebagian rentang frame laten di-*mask* sebelum masuk Transformer. Model dilatih mengenali kode
terkuantisasi yang benar untuk frame yang di-mask di antara sejumlah pengecoh (contrastive loss), ditambah
diversity loss agar seluruh codebook terpakai.

Saat **fine-tuning** untuk ASR, modul kuantisasi dibuang dan ditambahkan satu lapisan linear yang memetakan setiap
frame keluaran Transformer ke distribusi peluang atas vocabulary karakter. Model dilatih dengan **CTC loss** [2]. CTC
tidak butuh penyejajaran frame-ke-karakter: loss menjumlahkan peluang semua penyejajaran yang mungkin, dengan bantuan
token *blank*. Penyejajaran itu, setelah karakter berulang digabung dan blank dibuang, menghasilkan transkrip target.

### 3.2 Alasan pemilihan wav2vec 2.0 dan XLS-R

- **Data bertranskrip sangat sedikit.** Data train hanya 1,91 jam dari 12 penutur. Melatih model end-to-end dari
  nol dengan data sebanyak itu tidak realistis. Representasi pretrained menurunkan kebutuhan data: pada paper aslinya,
  fine-tuning dengan 10 menit data berlabel sudah menghasilkan model yang dapat dipakai [1].
- **XLS-R sebagai model utama** [3]. Model ini di-pretrain pada ±436 ribu jam audio dari 128 bahasa (VoxPopuli, MLS,
  CommonVoice, VoxLingua107, BABEL), sehingga representasinya tidak terikat satu bahasa. Bahasa Jawa termasuk bahasa yang
  kekurangan data, dan model multibahasa dikenal lebih baik untuk kasus ini daripada model satu bahasa. Eksperimen awal
  memakai XLS-R 300M; model final memakai **XLS-R 1B**, yang pada pengaturan yang sama (lr 1e-4, 30 epoch, korpus lama)
  menurunkan WER validation dari 0,525 menjadi 0,428.
- **wav2vec2-base sebagai pembanding** [1]. Model ini hanya di-pretrain pada 960 jam bahasa Inggris (LibriSpeech) dan
  ukurannya ±3 kali lebih kecil daripada XLS-R 300M. Perbandingan keduanya menunjukkan pengaruh pretraining multibahasa
  dan ukuran model.
- Keduanya **checkpoint pretrained saja** (belum di-fine-tune untuk ASR), sesuai catatan spesifikasi bahwa eksperimen
  utama wav2vec 2.0 adalah fine-tuning dengan data korpus sendiri.

### 3.3 Cara kerja model

```
waveform 16 kHz (T sampel)
  -> z-normalisasi per ujaran                      (feature extractor)
  -> CNN 7 lapis, stride total 320                 -> T/320 frame x 512   (50 frame/detik)
  -> feature projection (LayerNorm + Linear)       -> frame x 1280        (300M: 1024; base: 768)
  -> positional embedding konvolusi + Transformer  -> frame x 1280        (48 lapis; 300M: 24; base: 12)
  -> Linear (lm_head, baru)                        -> frame x 29 logit    (vocab karakter + [PAD]/blank)
  -> training : CTC loss terhadap label karakter
  -> inferensi: beam search CTC + model bahasa n-gram (pembanding: greedy / argmax per frame)
```

Contoh: segmen 4,8 detik = 76.800 sampel menjadi 239 frame. Label CTC tidak boleh lebih panjang dari jumlah frame.
Karena itu `data.py` membuang segmen yang teksnya melebihi ±50 karakter per detik.

### 3.4 Kelebihan dan keterbatasan untuk bahasa low-resource

| Kelebihan | Keterbatasan |
|---|---|
| Memakai pengetahuan akustik dari ribuan jam audio tanpa transkrip | Model besar (1B: 963 juta parameter; 300M: 315 juta). Fine-tuning 1B memakai GPU 40 GB |
| Langsung dari waveform, tanpa merancang fitur (MFCC/log-Mel) | Prediksi per karakter, sehingga ejaan kata bisa salah walau bunyinya benar; model bahasa n-gram hanya mengurangi sebagian |
| CTC tidak butuh penyejajaran manual waktu-ke-karakter | Rawan overfitting pada data 1,9 jam, dan validation hanya 4 penutur |
| XLS-R sudah melihat banyak bahasa, termasuk bahasa Asia Tenggara | Variasi dialek (Arekan, Mataraman, dll.) dan campur kode bahasa Indonesia tetap harus dipelajari dari data yang sedikit |

### 3.5 Koordinasi dengan kelompok lain

K7 dan K3 sama-sama memakai wav2vec 2.0 dengan korpus gabungan 20 penutur. Yang disepakati (`corpus/KESEPAKATAN.md`):
format audio 16 kHz mono 16-bit, split tetap speaker-independent 12/4/4 penutur, unit data berupa segmen per ujaran
sesuai annotation, aturan normalisasi teks untuk skoring, serta WER/CER corpus-level dengan `jiwer`. Checkpoint,
hyperparameter, dan kode pelatihan boleh berbeda antarkelompok.

---

## Bab 4. Arsitektur dan Konfigurasi Model

### 4.1 Pretrained model

| | Model final | Pembanding | Pembanding |
|---|---|---|---|
| Nama | XLS-R 1B | XLS-R 300M | wav2vec 2.0 Base |
| ID Hugging Face | `facebook/wav2vec2-xls-r-1b` | `facebook/wav2vec2-xls-r-300m` | `facebook/wav2vec2-base` |
| Revisi (commit) | `35eaea9a0ed0f97592277d79208e40ab8917d1e3` | `1a640f32ac3e39899438a2931f9924c02f080a54` | `0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8` |
| Sumber unduhan | https://huggingface.co/facebook/wav2vec2-xls-r-1b | https://huggingface.co/facebook/wav2vec2-xls-r-300m | https://huggingface.co/facebook/wav2vec2-base |
| Lisensi | Apache-2.0 | Apache-2.0 | Apache-2.0 |
| Data pretraining | ±436 rb jam, 128 bahasa | ±436 rb jam, 128 bahasa | LibriSpeech 960 jam, bahasa Inggris |
| Ukuran file | 3,86 GB | 1,27 GB | 0,38 GB |
| Transformer | 48 lapis, 1280 dim, 16 head, FFN 5120 | 24 lapis, 1024 dim, 16 head, FFN 4096 | 12 lapis, 768 dim, 12 head, FFN 3072 |
| Normalisasi CNN | layer norm (stable layer norm) | layer norm (stable layer norm) | group norm |
| Attention mask saat input | ya | ya | **tidak** (cukup di-pad nol) |
| Parameter total (dengan head CTC 29 token) | 962.534.557 | 315.468.445 | 94.394.013 |
| Parameter CNN (dibekukan) | 4.210.176 | 4.210.176 | 4.200.448 |
| Parameter yang dilatih | 958.324.381 | 311.258.269 | 90.193.565 |

Jumlah parameter dihitung dari config checkpoint (`Wav2Vec2ForCTC` di device `meta`). Main.ipynb bagian 4 (XLS-R 300M) mencetak
angka yang sama dari model yang diunduh.

### 4.2 Alur kerja sistem

```
corpus/ (WAV + annotation + metadata + split.csv)
  │  data.build_utterances           1 baris manifest = 1 segmen ujaran (start-end dari annotation)
  ▼
data/manifests/{train,val,test}.csv ──► text.normalize_for_training ──► text_norm ──► Wav2Vec2CTCTokenizer ──► labels
  │
  │  audio.load_segment              potong segmen, mono, resample ke 16 kHz, float32
  ▼
Wav2Vec2FeatureExtractor             z-normalisasi per ujaran ──► input_values
  │
  ▼
DataCollatorCTCWithPadding           pad audio (0) + attention_mask (XLS-R) ; pad label (-100)
  │
  ▼
Wav2Vec2ForCTC (fine-tuning)         CNN beku → Transformer → lm_head → CTC loss       (train.py)
  │  checkpoint terbaik = WER validation terendah
  ▼
Inferensi                            beam search CTC + LM n-gram → transkrip            (infer.py, lm.py)
  ▼
Evaluasi                             text.normalize ref & hyp → WER/CER corpus-level    (metrics.py)
```

### 4.3 Library dan framework

Training dijalankan di Google Colab Pro dengan GPU NVIDIA A100-SXM4 40 GB (CUDA 13.0). Kolom "Colab" diambil dari sel
versi di `colab_train.ipynb` (bagian 7) dan menjadi versi yang dilaporkan. Kolom "Laptop" adalah versi untuk menguji
kode di CPU (`tests/`). Kode berjalan di kedua lingkungan.

| Library | Colab (training) | Laptop (tes CPU) | Kegunaan | Sumber |
|---|---|---|---|---|
| Python | 3.13.16 | 3.12.4 | | python.org |
| PyTorch | 2.14.1+cu130 | 2.12.1 (CPU) | tensor, autograd, CTC loss | https://pytorch.org |
| Hugging Face Transformers | 5.22.1 | 5.17.0 | `Wav2Vec2CTCTokenizer`, `Wav2Vec2FeatureExtractor`, `Wav2Vec2Processor`, `Wav2Vec2ForCTC`, `Trainer` | https://github.com/huggingface/transformers |
| Hugging Face Datasets | 4.8.5 | 5.0.0 | dataset untuk Trainer | https://github.com/huggingface/datasets |
| Accelerate | 1.15.0 | 1.15.0 | backend Trainer | https://github.com/huggingface/accelerate |
| soundfile | 0.14.0 | 0.14.0 | membaca potongan WAV | https://github.com/bastibe/python-soundfile |
| librosa | 0.11.0 | 1.0.0 | resample ke 16 kHz, deteksi hening | https://librosa.org |
| jiwer | 4.0.0 | | WER/CER validation | https://github.com/jitsi/jiwer |
| NumPy / pandas | 2.4.6 / 2.2.3 | 2.4.3 / 3.0.1 | array dan manifest | |

Kode collator dan pemuatan model mengikuti pola tutorial Hugging Face "Fine-tuning XLS-R for Multi-Lingual ASR with
Transformers" [4] (bagian `DataCollatorCTCWithPadding` dan `Wav2Vec2ForCTC.from_pretrained`), dengan beberapa perubahan:
feature extractor diambil dari checkpoint dan tidak ada token `<s>`/`</s>`.

### 4.4 Konfigurasi model

| Parameter | Nilai | Alasan |
|---|---|---|
| `vocab_size` | 29 (`[PAD]`, `[UNK]`, a–z, `\|`) | vocab dari `data/vocab.json`. Tanpa `<s>`/`</s>` karena CTC tidak memakainya |
| `pad_token_id` | 0 (`[PAD]`) | dipakai juga sebagai **blank CTC** |
| `ctc_loss_reduction` | `mean` | loss dibagi panjang target, sehingga stabil untuk segmen beda panjang |
| `ctc_zero_infinity` | `True` | segmen yang labelnya lebih panjang dari jumlah frame tidak membuat loss menjadi inf/NaN |
| `freeze_feature_encoder` | `True` | CNN sudah bagus dari pretraining. Membekukannya menghemat memori dan mencegah overfitting pada data 1,9 jam |
| `mask_time_prob` | 0,05 (`ExperimentConfig`) | SpecAugment pada frame laten sebagai regularisasi. Panjang mask 10 frame (bawaan checkpoint) |
| `layerdrop` | 0,0 (`ExperimentConfig`) | XLS-R bawaan 0,1. Dimatikan sebagai titik awal; boleh divariasikan Anggota 3 |
| dropout (hidden, attention, feat_proj) | 0,1 (bawaan checkpoint) | tidak diubah |
| `do_normalize` | `True` (bawaan checkpoint) | z-normalisasi per ujaran (lihat 5.1) |
| `sampling_rate` | 16.000 Hz | sesuai pretraining |

Hyperparameter training (learning rate, batch, epoch, warmup, fp16) ada di `ExperimentConfig`. Nilai finalnya
ditetapkan Anggota 3 (Bab 5.5, 6, Lampiran D).

### 4.5 Strategi decoding dan inferensi

- **Greedy CTC decoding**: ambil token dengan logit tertinggi di setiap frame, gabungkan token berulang yang
  berurutan, buang blank `[PAD]`, lalu ganti `|` dengan spasi (`processor.batch_decode`). Tanpa model bahasa.
- Input demo/mikrofon dengan sample rate apa pun dijadikan mono lalu di-resample ke 16 kHz (`audio.to_mono`,
  `audio.resample`) sebelum masuk processor.
- `attention_mask` hanya dikirim untuk XLS-R. Untuk wav2vec2-base, batch cukup di-pad nol, sesuai cara model itu
  di-pretrain. Processor yang tersimpan bersama checkpoint fine-tuning sudah membawa pengaturan ini.
- **Beam search + model bahasa n-gram** (`src/lm.py`, `colab_train.ipynb` bagian 3 dan 4): pyctcdecode 0.5.0 [Kensho,
  github.com/kensho-technologies/pyctcdecode] dengan n-gram KenLM [Heafield 2011, github.com/kpu/kenlm] yang dilatih
  `lmplz` (modified Kneser-Ney) dari transkrip training saja, opsional ditambah Wikipedia bahasa Jawa. Skor beam =
  log P_ctc + alpha·log P_lm + beta·jumlah kata. Pilihan LM, alpha, dan beta ditentukan dengan WER validation; test
  dievaluasi sekali. Alur mengikuti von Platen (2022), huggingface.co/blog/wav2vec2-with-ngram.

  Hasil pada korpus `264ae59` (beam 64; LM, alpha, beta dipilih dengan WER validation; `colab_train.ipynb` bagian 4):

  | Model | Decoding | WER val | WER test | CER test | LM terpilih (alpha, beta) |
  |---|---|---|---|---|---|
  | `xlsr1b_lr1e4_v2` | greedy | 0,3986 | 0,4056 | 0,1371 | |
  | `xlsr1b_lr1e4_v2` | + LM training | 0,3587 | 0,3518 | 0,1298 | 3-gram (0,3; −1,0) |
  | `xlsr1b_lr1e4_v2` | + LM training + Wikipedia | 0,3568 | 0,3453 | 0,1284 | 3-gram (0,9; 3,0)* |
  | `xlsr1b_lr1e4_sp_e60_v2` | greedy | 0,3902 | 0,3845 | 0,1296 | |
  | **`xlsr1b_lr1e4_sp_e60_v2`** | **+ LM training (hasil akhir)** | **0,3554** | **0,3389** | **0,1221** | 2-gram (0,7; 2,0) |
  | `xlsr1b_lr1e4_sp_e60_v2` | + LM training + Wikipedia | 0,3526 | 0,3312 | 0,1205 | 3-gram (0,9; 3,0)* |

  Hasil utama memakai LM dari **transkrip training saja**, sehingga tidak memerlukan data di luar korpus. LM dengan
  tambahan Wikipedia bahasa Jawa (`wikimedia/wikipedia`, subset `20231101.jv`) hanya pembanding. \* Pilihan beta berada di
  tepi grid, jadi angkanya mungkin belum optimum. Angka validation di sini dihitung atas 280 segmen, sehingga sedikit
  berbeda dari WER validation selama training (276 segmen).

  Sebelum pembaruan korpus (`859ae20`, ejaan K3 lama, referensi test berbeda sehingga **tidak sebanding**): 300M
  `xlsr300m_e60` 0,4924 greedy / 0,4385 + LM; 300M speed perturbation 0,4806 / 0,4195; `xlsr1b_lr1e4` 0,4178 / 0,3682.
  Disfluency (ee, eh, hmm, dst.) dibuang dari label training dan teks LM sejak `264ae59`, tetapi tetap dihitung saat
  skoring.

---

## Bab 5. Implementasi dan Preprocessing

### 5.1 Preprocessing audio

**Format.** Seluruh 327 file sudah 16 kHz mono PCM 16-bit. Pada versi korpus sebelumnya, tiga file K3/S05 berformat
48 kHz dan satu file (`K3/S05/S05_T04_005.wav`) kosong. Keduanya diperbaiki di repositori korpus bersama (commit
`859ae20`). `audio.load_segment` tetap me-resample file yang bukan 16 kHz (`librosa.resample`, metode soxr_hq) saat
dimuat, sehingga korpus asli tidak perlu diubah bila masalah ini muncul lagi.

**Segmentasi.** File asli panjangnya sampai ±220 detik, terlalu panjang untuk satu input wav2vec 2.0 (memori
attention naik kuadratik terhadap panjang). Segmentasi dilakukan dengan **batas `start`/`end` dari annotation
manusia** (KESEPAKATAN poin 2), bukan VAD atau forced alignment. Dengan begitu setiap segmen sudah berpasangan dengan
transkripnya dan tidak perlu penyejajaran ulang. `audio.load_segment` hanya membaca potongan itu dari disk. Hasilnya:
segmen rata-rata 7,9 s, maksimum 24,2 s, sudah di bawah batas ±30 s. Saat training, segmen > `max_duration_s` = 20 s
dibuang untuk menghemat VRAM: 3 dari 852 segmen train. Filter yang sama berlaku untuk validation selama training (4
dari 280 segmen), jadi WER validation di log training dihitung atas 276 segmen. Test tidak punya segmen > 20 s, jadi
evaluasi akhir tidak terkena.
Segmentasi dilakukan setelah split, sehingga semua segmen dari satu penutur tetap berada di set yang sama.

**Normalisasi amplitudo.** Level rekaman antarpenutur sangat berbeda:

| Ukuran (median per segmen) | Nilai |
|---|---|
| RMS penutur paling pelan / paling keras | −35,6 dB (K3_S06, test) / −16,2 dB (K3_S03, train) |
| Peak penutur paling pelan | 0,07 (K3_S06) |
| Segmen dengan clipping (peak ≥ 0,999) | 176 dari 1.506 |
| DC offset | ±0 |

Feature extractor wav2vec 2.0 (`do_normalize=True`) melakukan **z-normalisasi per ujaran**: x' = (x − μ) / σ. Operasi
ini kebal terhadap penguatan dan pergeseran DC, karena untuk a > 0, z(a·x + b) = z(x). Artinya perbedaan level antar
penutur sudah dihilangkan sebelum audio masuk model, dan normalisasi peak tambahan tidak mengubah apa pun. Ini diuji:
selisih maksimum input model dengan dan tanpa `audio.normalize_amplitude` adalah 8,8·10⁻⁵ (galat pembulatan float32).
Karena itu `normalize_amplitude` (hapus DC + peak 0,95) **tidak dipasang di jalur training**. Fungsi ini hanya dipakai
untuk mendengarkan dan memplot audio. Clipping tidak bisa diperbaiki dengan normalisasi. Segmen yang clipping
dicatat sebagai bahan analisis kesalahan (Bab 8.4).

**VAD/trimming hening: tidak dipakai.** Dengan `librosa.effects.trim` (ambang 30 dB di bawah puncak), hening di awal
dan akhir segmen hanya **4,0% dari total durasi** (median ±0,1 s per sisi), karena batas segmen annotation sudah rapat.
CTC memetakan frame hening ke blank, sehingga sisa hening tidak mengganggu. Trimming juga berisiko memotong konsonan
lemah di awal/akhir ujaran pada penutur yang rekamannya pelan.

### 5.2 Ekstraksi fitur

Tidak ada ekstraksi fitur manual (MFCC atau log-Mel). wav2vec 2.0 menerima **waveform mentah** yang sudah
dinormalisasi, lalu fiturnya dipelajari oleh feature encoder CNN:

| Lapis CNN | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Kernel | 10 | 3 | 3 | 3 | 3 | 2 | 2 |
| Stride | 5 | 2 | 2 | 2 | 2 | 2 | 2 |
| Kanal | 512 | 512 | 512 | 512 | 512 | 512 | 512 |

Stride total 5·2⁶ = 320 sampel = **20 ms per frame** (50 frame/detik). Medan reseptif 400 sampel = **25 ms**. Angka ini
mirip pengaturan jendela 25 ms dan hop 10–20 ms pada fitur klasik, tetapi filternya dipelajari dari data, bukan bank
filter Mel yang dirancang tangan. Fitur 512 dimensi ini lalu diproyeksikan ke 1024 dimensi (768 untuk base) dan
dikontekstualisasi oleh Transformer. Representasi keluaran Transformer inilah yang dipetakan ke karakter.

### 5.4 Struktur kode dan modul utama

| File | Isi utama | PJ |
|---|---|---|
| `src/structs.py` | `Paths`, `Utterance`, `ExperimentConfig`, `Prediction`, `EvalResult` (format data antartahap) | bersama |
| `src/data.py` | pemeriksaan korpus, manifest, ringkasan penutur | Anggota 1 |
| `src/text.py` | `normalize`, `build_vocab` | Anggota 1 |
| `src/audio.py` | `load_segment` (potong + mono + resample), `resample`, `to_mono`, `normalize_amplitude` | Anggota 2 |
| `src/model.py` | `build_processor` (tokenizer CTC + feature extractor), `build_model` (`Wav2Vec2ForCTC`), `DataCollatorCTCWithPadding` | Anggota 2 |
| `src/train.py` | `prepare_dataset`, `make_compute_metrics`, `train` | Anggota 3 |
| `src/metrics.py` | WER/CER corpus-level, analisis kesalahan | Anggota 4 |
| `src/infer.py` | `load_trained`, `transcribe`, `predict_manifest` | Anggota 5 |
| `tests/test_audio_model.py` | self-check audio dan model tanpa GPU | Anggota 2 |
| `main.ipynb` | alur lengkap. Setiap bagian hanya memanggil fungsi `src/` | semua |

Kontrak modul Anggota 2 yang dipakai tahap lain:

```python
processor = model.build_processor(paths, cfg.checkpoint)        # tokenizer + feature extractor sesuai checkpoint
mdl       = model.build_model(cfg, processor)                   # Wav2Vec2ForCTC, CNN dibekukan
collator  = model.DataCollatorCTCWithPadding(processor)         # untuk Trainer(data_collator=...)
wav       = audio.load_segment(utt, paths)                      # float32, 16 kHz
x         = processor(wav, sampling_rate=16000).input_values[0]
y         = processor.tokenizer(utt.text_norm).input_ids
```

### 5.6 Kendala teknis dan alternatif

| Kendala | Penanganan |
|---|---|
| File audio panjang (sampai ±220 s) | dipotong sesuai `start`/`end` annotation (maks 24,2 s). Segmen > 20 s dibuang saat training |
| Format tidak seragam pada korpus awal (3 file 48 kHz, 1 file kosong) | dilaporkan ke repositori korpus bersama dan diperbaiki di commit `859ae20`. `load_segment` tetap me-resample bila perlu |
| Level rekaman beda ±20 dB, 176 segmen clipping | z-normalisasi feature extractor. Clipping dicatat untuk analisis kesalahan |
| Ejaan transkrip K3 berbeda dari K7 (`koyo`/`kaya`, `opo`/`apa`) | disamakan di repositori korpus bersama (commit `264ae59`), lalu model final dilatih ulang |
| VRAM XLS-R 1B | gradient checkpointing; puncak ±35–39 GB, hanya muat di A100 |
| Perbedaan input XLS-R (attention mask) dan wav2vec2-base (tanpa mask) | feature extractor dimuat dari checkpoint masing-masing, bukan ditulis tangan |
| Laptop anggota tanpa GPU (RAM 8 GB) | training di Google Colab Pro (A100 40 GB). Kode diuji di CPU dengan model wav2vec2 mini acak (`tests/`) |
| VRAM XLS-R 300M | fp16, CNN dibekukan, segmen ≤ 20 s. Di A100, batch 8 dan batch 16 (8 × accumulation 2) muat tanpa `gradient_checkpointing` |
| Runtime Colab bisa terputus | checkpoint tiap 200 step ke Google Drive (`outputs/` di-symlink ke Drive), resume otomatis. Checkpoint yang terpotong saat ditulis (tanpa `trainer_state.json`) dilewati oleh `train.last_complete_checkpoint` |
| Repositori kode privat, perlu di-clone di Colab | token GitHub classic (scope `repo`) disimpan di Colab Secrets, tidak ditulis di notebook |
| **wav2vec2-base macet di keluaran blank** (WER 1,0, loss ±2,9) dengan lr 3e-4, bahkan setelah 60 epoch | lr diturunkan ke 1e-4: base mulai keluar dari fase blank di step ±1.500 (XLS-R di step ±300). Melatih `lm_head` saja selama 500 step pertama (resep paper [1]) dengan lr 5e-5 tidak mempercepat dan hasilnya sedikit lebih buruk. Lihat tabel di bawah |
| Val loss naik sementara WER validation masih turun (overfitting pada loss) | checkpoint dipilih dengan WER validation, bukan loss |
| Data hanya 1,9 jam, rawan overfitting | CNN dibekukan, SpecAugment (`mask_time_prob`), dropout bawaan, checkpoint dipilih dengan WER validation |
| Dialek dan campur kode | ditangani lewat analisis per dialek (Bab 8.3), lihat keterbatasan di `docs/data_split.md` |

Riwayat run yang mendasari baris di atas (korpus lama; validation 276 segmen, A100; waktu = `train_runtime`). Dua run
`*_baseline` memakai manifest sebelum korpus `859ae20` (train 2 segmen lebih sedikit); manifest validation sama untuk semua run.

| exp_id | Model | lr | Batch efektif | Epoch | WER val terbaik | CER val | Keluar fase blank | Waktu |
|---|---|---|---|---|---|---|---|---|
| `xlsr300m_baseline` | XLS-R 300M | 3e-4 | 16 | 30 | **0,503** | **0,169** | step ±300 | ±35 mnt |
| `xlsr300m_bs8_e60` (`mask_time_prob` 0) | XLS-R 300M | 3e-4 | 8 | 60 | 0,509 | 0,174 | step ±400 | 91 mnt |
| `w2v2base_baseline` | base | 3e-4 | 16 | 30 | 1,000 | 1,000 | tidak | |
| `w2v2base_bs8_e60` | base | 3e-4 | 8 | 60 | 1,000 | 1,000 | tidak | 76 mnt |
| `w2v2base_lr1e4` | base | 1e-4 | 8 | 30 | 0,652 | 0,216 | step ±1.500 | 39 mnt |
| `w2v2base_lr5e5_freeze` (`lm_head` saja 500 step) | base | 5e-5 | 8 | 40 | 0,669 | 0,224 | step ±1.500 | 52 mnt |

---

## Referensi

1. A. Baevski, H. Zhou, A. Mohamed, M. Auli. *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech
   Representations.* NeurIPS 2020. arXiv:2006.11477.
2. A. Graves, S. Fernández, F. Gomez, J. Schmidhuber. *Connectionist Temporal Classification: Labelling Unsegmented
   Sequence Data with Recurrent Neural Networks.* ICML 2006.
3. A. Babu et al. *XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale.* Interspeech 2022.
   arXiv:2111.09296.
4. P. von Platen. *Fine-tuning XLS-R for Multi-Lingual ASR with 🤗 Transformers.* Hugging Face Blog, 2021.
   https://huggingface.co/blog/fine-tune-xlsr-wav2vec2
5. T. Wolf et al. *Transformers: State-of-the-Art Natural Language Processing.* EMNLP 2020 (System Demonstrations).
