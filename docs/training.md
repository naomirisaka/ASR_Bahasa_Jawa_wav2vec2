# Fine-tuning dan Eksperimen

Catatan fine-tuning wav2vec 2.0 dengan CTC: lingkungan komputasi, metode, konfigurasi final, daftar run beserta waktu
training, dan hasil eksperimen. Kode: `src/train.py`, notebook training: `colab_train.ipynb`, ringkasan tanpa GPU:
`main.ipynb` Bagian 5. `config.json` dan `log_history.json` setiap run ada di `results/runs/<exp_id>/`. Model hasil
fine-tuning: lihat README, bagian "Model final".

## Lingkungan

- Google Colab Pro, GPU NVIDIA A100-SXM4 40 GB dan 80 GB, serta NVIDIA L4 24 GB untuk dua run 300M
  (`xlsr300m_e60_sp`, `xlsr300m_e60_ejaan`). Versi library: `docs/model.md` Bab 4.3 (transformers 5.22.1,
  datasets 4.8.5, accelerate 1.15.0, PyTorch 2.14.1+cu130).
- Checkpoint disimpan ke Google Drive setiap 200 step. Bila runtime terputus, menjalankan sel yang sama melanjutkan
  training dari checkpoint lengkap terakhir.
- Sejak run variasi, `log_history.json` mencatat per sesi training: waktu, nama GPU, VRAM total, dan VRAM puncak
  (`sessions`), serta waktu total semua sesi (`train_seconds_total`). Run awal belum mencatat ini.

## Metode fine-tuning

| Komponen | Pengaturan |
|---|---|
| Model | `Wav2Vec2ForCTC`: encoder pretrained + lapisan linear baru (29 token karakter), CTC loss (`ctc_loss_reduction="mean"`) |
| Bagian yang dilatih | Transformer dan lapisan output. Feature encoder CNN dibekukan [1, 3] |
| Optimizer | AdamW (`adamw_torch_fused`), β1 0,9, β2 0,999, ε 1e-8, weight decay 0, gradient clipping 1,0 (default `Trainer`) |
| Learning rate | warmup linear selama 10% total step, lalu turun linear ke 0 |
| Presisi | mixed precision fp16 |
| Regularisasi | masking frame laten `mask_time_prob` 0,05 (mirip SpecAugment), dropout 0,1 bawaan checkpoint, `layerdrop` 0 |
| Augmentasi (run `*_sp` saja) | speed perturbation [5]: setiap kali segmen training diambil, kecepatannya dipilih acak dari 0,9 / 1,0 / 1,1 (resampling, tempo dan nada ikut berubah). Jumlah segmen dan step per epoch tidak bertambah. Validation memakai audio asli |
| Data | train 849 segmen (segmen > 20 s dibuang), validation 276 segmen. Run `*_v2` memakai korpus `264ae59` (ejaan K3 disamakan ke K7) dan label training tanpa disfluency; run lain memakai korpus sebelumnya |
| Evaluasi | WER dan CER validation setiap 200 step (normalisasi `text.normalize`, corpus-level dengan `jiwer`). Referensi validation memakai transkrip lengkap, termasuk disfluency |
| Pemilihan checkpoint | WER validation terendah (`load_best_model_at_end`, `metric_for_best_model="wer"`); test tidak dipakai |
| Seed | 42 |

## Konfigurasi model final

Model final **`xlsr1b_lr1e4_sp_e60_v2`** (XLS-R 1B): WER validation **0,3887**, CER validation **0,1325** (decoding greedy,
276 segmen). Pada test, WER 0,3845 dengan greedy dan **0,3389** (CER 0,1221) dengan beam search + model bahasa 2-gram dari
transkrip training saja. Decoding dan pemilihan bobot LM ada di `docs/model.md` Bab 4.5.

| Parameter | Nilai | Dasar penetapan |
|---|---|---|
| Checkpoint | `facebook/wav2vec2-xls-r-1b` [2] | korpus lama, lr 1e-4 dan 30 epoch: 1B 0,4283 vs 300M (`xlsr300m_lr1e4`) 0,5252 |
| Learning rate | 1e-4 | satu nilai saja, tidak divariasikan pada 1B |
| Batch | 8 per device × gradient accumulation 2 = 16 efektif (54 step/epoch) | sama dengan 300M |
| Epoch | 60 (3.240 step) | korpus lama, dengan speed perturbation: 60 epoch 0,4108 vs 30 epoch 0,4192. Pada run ini kurva hampir mendatar di akhir (0,3889 di step 3.200) |
| Speed perturbation | 0,9 / 1,0 / 1,1 | augmentasi untuk data train yang hanya 1,9 jam [5] |
| `mask_time_prob` | 0,05 | sama dengan 300M |
| Gradient checkpointing | ya | VRAM puncak 35,3 GB; dilanjutkan di A100 40 GB tanpa masalah |
| Freeze feature encoder, fp16 | ya | sama dengan 300M |

Waktu training 135 menit dalam 2 sesi (A100 80 GB sampai step 1.400, lalu A100 40 GB). Model final dipilih dengan
validation: `xlsr1b_lr1e4_sp_e60_v2` lebih baik daripada `xlsr1b_lr1e4_v2` dengan greedy (0,3902 vs 0,3986) maupun dengan
LM training (0,3554 vs 0,3587; 280 segmen). Arah selisih di test sama (0,3389 vs 0,3518).

## Konfigurasi XLS-R 300M (`xlsr300m_e60`, pembanding)

Model final sebelum run 1B: WER validation 0,4853, CER validation 0,1632. Dasar penetapan hyperparameter berikut juga
dipakai untuk 1B.

| Parameter | Nilai | Dasar penetapan |
|---|---|---|
| Checkpoint | `facebook/wav2vec2-xls-r-300m` | XLS-R 0,5033 vs wav2vec2-base terbaik 0,6524 pada 30 epoch |
| Learning rate | 3e-4 | nilai [3]. Variasi pada 30 epoch: 1e-4 → 0,5252; **3e-4 → 0,5033**; 5e-4 → 0,7598 |
| Batch | 8 per device × gradient accumulation 2 = 16 efektif (54 step/epoch) | [3] memakai 32 efektif; dengan 849 segmen, batch 16 memberi 54 update/epoch (32 hanya 27). VRAM puncak 31,7 GB di A100 tanpa gradient checkpointing |
| Epoch | 60 (3.240 step, warmup 324 step) | 30 epoch belum konvergen (WER masih turun di akhir); 60 epoch → 0,4853, kurva mendatar sejak step ±2.800 |
| `mask_time_prob` | 0,05 | nilai [3]. Tanpa masking → 0,5324 dan train loss 0,030 (overfitting) |
| Freeze feature encoder | ya | [1, 3]; hemat memori dan mengurangi overfitting pada 1,9 jam data |
| fp16 | ya | hemat VRAM dan lebih cepat; didukung A100 maupun T4 |

Perbedaan dengan [3]: batch efektif 16 (bukan 32), 60 epoch (bukan 30), warmup 10% (bukan 500 step), dropout 0,1
(bukan 0,0), tanpa gradient checkpointing dan `group_by_length`. Konfigurasi ini memerlukan GPU ±32 GB; di GPU 16 GB
(mis. T4) batch per device perlu diperkecil dengan gradient accumulation diperbesar (batch efektif tetap 16) dan/atau
gradient checkpointing dinyalakan.

Default `ExperimentConfig` tetap 30 epoch agar `xlsr300m_baseline` dapat direproduksi; `xlsr300m_e60` dan run 1B
ditetapkan lewat `config.json` masing-masing (dijalankan dari `colab_train.ipynb` bagian 2).

## Daftar run

Validation 276 segmen. Pengaturan yang tidak tercantum sama untuk semua run (lihat Metode fine-tuning). Tiga baris `*_v2*`
memakai korpus `264ae59`; WER-nya **tidak sebanding** dengan baris lain.

| exp_id | Checkpoint | lr | Batch × accum | Epoch | `mask_time_prob` | Lainnya | Total step | WER val (step) | CER val | Train loss akhir | Waktu |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **`xlsr1b_lr1e4_sp_e60_v2`** | XLS-R 1B | 1e-4 | 8 × 2 | 60 | 0,05 | gradient checkpointing, speed perturbation, korpus `264ae59` | 3.240 | **0,3887** (3.240) | **0,1325** | 0,046 | 135 mnt (2 sesi, A100 80 dan 40 GB) |
| `xlsr1b_lr1e4_v2` | XLS-R 1B | 1e-4 | 8 × 2 | 30 | 0,05 | gradient checkpointing, korpus `264ae59` | 1.620 | 0,3961 (1.620) | 0,1365 | 0,098 | 67 mnt (A100 80 GB) |
| `xlsr1b_lr1e4_v2_raw` | XLS-R 1B | 1e-4 | 8 × 2 | 30 | 0,05 | gradient checkpointing, korpus `264ae59`, label tanpa normalisasi | 1.620 | 0,4284 (1.620) | 0,1410 | 0,129 | 68 mnt (A100 40 GB) |
| `xlsr1b_lr1e4` | XLS-R 1B | 1e-4 | 8 × 2 | 30 | 0,05 | gradient checkpointing | 1.620 | 0,4283 (1.620) | 0,1479 | 0,098 | 65 mnt (2 sesi, A100 80 GB) |
| `xlsr1b_lr1e4_sp` | XLS-R 1B | 1e-4 | 8 × 2 | 30 | 0,05 | gradient checkpointing, speed perturbation | 1.620 | 0,4192 (1.620) | 0,1432 | 0,101 | 68 mnt (A100 80 GB) |
| `xlsr1b_lr1e4_sp_e60` | XLS-R 1B | 1e-4 | 8 × 2 | 60 | 0,05 | gradient checkpointing, speed perturbation | 3.240 | 0,4108 (3.240) | 0,1408 | 0,045 | 135 mnt (A100 40 GB) |
| `xlsr300m_e60_sp` | XLS-R 300M | 3e-4 | 8 × 2 | 60 | 0,05 | speed perturbation | 3.240 | 0,4670 (3.000) | 0,1583 | 0,066 | 126 mnt (L4) |
| `xlsr300m_e60_ejaan` | XLS-R 300M | 3e-4 | 8 × 2 | 60 | 0,05 | label ejaan K3 disamakan ke K7 | 3.240 | 0,4560† (3.000) | 0,1594† | 0,078 | 123 mnt (L4) |
| `xlsr300m_e60` | XLS-R 300M | 3e-4 | 8 × 2 | 60 | 0,05 | | 3.240 | 0,4853 (3.200) | 0,1632 | 0,074 | 85 mnt |
| `xlsr300m_baseline` | XLS-R 300M | 3e-4 | 8 × 2 | 30 | 0,05 | | 1.620 | 0,5033 (1.620) | 0,1691 | 0,172 | tidak tercatat* |
| `xlsr300m_bs8_e60` | XLS-R 300M | 3e-4 | 8 × 1 | 60 | 0,0 | | 6.420 | 0,5089 (6.200) | 0,1735 | 0,001 | tidak tercatat* |
| `xlsr300m_lr1e4` | XLS-R 300M | 1e-4 | 8 × 2 | 30 | 0,05 | | 1.620 | 0,5252 (1.620) | 0,1715 | 0,581 | 43 mnt |
| `xlsr300m_mask0` | XLS-R 300M | 3e-4 | 8 × 2 | 30 | 0,0 | | 1.620 | 0,5324 (1.620) | 0,1834 | 0,030 | 43 mnt |
| `xlsr300m_lr5e4` | XLS-R 300M | 5e-4 | 8 × 2 | 30 | 0,05 | | 1.620 | 0,7598 (1.620) | 0,2599 | 0,274 | 43 mnt |
| `w2v2base_lr1e4` | base | 1e-4 | 8 × 1 | 30 | 0,05 | | 3.210 | 0,6524 (3.000) | 0,2157 | 0,263 | 39 mnt |
| `w2v2base_lr5e5_freeze` | base | 5e-5 | 8 × 1 | 40 | 0,05 | `lm_head` saja 500 step pertama | 4.280 | 0,6689 (4.280) | 0,2236 | 0,309 | 52 mnt |
| `w2v2base_baseline` | base | 3e-4 | 8 × 2 | 30 | 0,05 | | 1.620 | 1,0000 | 1,0000 | 5,807 | 34 mnt |
| `w2v2base_bs8_e60` | base | 3e-4 | 8 × 1 | 60 | 0,05 | | 6.420 | 1,0000 | 1,0000 | 2,945 | 76 mnt |

Waktu run XLS-R variasi (`xlsr300m_e60`, `lr1e4`, `mask0`, `lr5e4`) = `train_seconds_total`, satu sesi di A100. Waktu run
wav2vec2-base = `train_runtime` satu sesi; GPU-nya tidak tercatat di log. \* Kedua run ini di-resume, dan log hanya
menyimpan waktu sesi terakhir. Karena `xlsr300m_lr1e4` dan `xlsr300m_mask0` hanya berbeda lr atau masking dari
`xlsr300m_baseline` (tidak memengaruhi kecepatan), `xlsr300m_baseline` diperkirakan juga ±43 mnt di A100. Run di L4
lebih lambat daripada di A100, jadi waktunya tidak bisa dibandingkan langsung. † WER/CER validation `xlsr300m_e60_ejaan`
dihitung dengan referensi validation yang juga disamakan ke ejaan K7, sehingga tidak sebanding dengan run lain;
perbandingan di test ada pada tabel skenario lanjutan.

## Skenario eksperimen dan hasil

Setiap run variasi hanya mengubah **satu** hal dari `xlsr300m_baseline`, sehingga perbedaan WER dapat dikaitkan dengan
perubahan itu.

| Skenario | Run | WER val | Selisih dari baseline | Pengamatan |
|---|---|---|---|---|
| Perbandingan checkpoint | `w2v2base_lr1e4` vs `xlsr300m_baseline` | 0,6524 vs 0,5033 | +0,149 | XLS-R (multibahasa, 315 jt parameter) jauh lebih baik dari wav2vec2-base (bahasa Inggris, 94 jt) |
| Jumlah epoch 30 → 60 | `xlsr300m_e60` | 0,4853 | −0,018 | lebih baik; WER mendatar di 0,485–0,49 sejak step ±2.800 |
| Learning rate 3e-4 → 1e-4 | `xlsr300m_lr1e4` | 0,5252 | +0,022 | belajar lebih lambat; WER masih turun di akhir (0,531 → 0,526 → 0,525) |
| Learning rate 3e-4 → 5e-4 | `xlsr300m_lr5e4` | 0,7598 | +0,257 | lr terlalu besar; WER 0,952 di step 400 (baseline 0,681) dan mendatar di ±0,76 |
| Masking 0,05 → 0 | `xlsr300m_mask0` | 0,5324 | +0,029 | overfitting: train loss 0,030 (baseline 0,172) |

Skenario lanjutan. Pembanding tiap baris adalah run yang hanya berbeda satu hal (bukan `xlsr300m_baseline`).

| Skenario | Run vs pembanding | WER val | Selisih | Pengamatan |
|---|---|---|---|---|
| Ukuran model 300M → 1B (lr 1e-4, 30 epoch) | `xlsr1b_lr1e4` vs `xlsr300m_lr1e4` | 0,4283 vs 0,5252 | −0,097 | perbaikan terbesar dari semua skenario |
| Speed perturbation, 300M 60 epoch | `xlsr300m_e60_sp` vs `xlsr300m_e60` | 0,4670 vs 0,4853 | −0,018 | di test juga membantu (dengan LM 0,4195 vs 0,4385) |
| Speed perturbation, 1B 30 epoch | `xlsr1b_lr1e4_sp` vs `xlsr1b_lr1e4` | 0,4192 vs 0,4283 | −0,009 | di test tidak membantu (greedy 0,4241 vs 0,4178) |
| Epoch 30 → 60, 1B + speed perturbation | `xlsr1b_lr1e4_sp_e60` vs `xlsr1b_lr1e4_sp` | 0,4108 vs 0,4192 | −0,008 | WER masih turun sampai step terakhir; di test juga membantu (greedy 0,4100 vs 0,4241) |
| Label ejaan K3 disamakan ke K7 | `xlsr300m_e60_ejaan` vs `xlsr300m_e60` | tidak sebanding† | | di test, dengan skoring ejaan K7 yang sama, tidak lebih baik (0,4883 vs 0,4786) |

Pada korpus `264ae59` (kedua run dilatih ulang; berbeda dua hal sekaligus, speed perturbation dan jumlah epoch):

| Run | WER val (training) | WER test greedy | WER test + LM training |
|---|---|---|---|
| `xlsr1b_lr1e4_v2` | 0,3961 | 0,4056 | 0,3518 |
| `xlsr1b_lr1e4_sp_e60_v2` | 0,3887 | 0,3845 | **0,3389** |

Hasil test dan efek beam search + LM: `docs/model.md` Bab 4.5.

### Perbandingan normalisasi teks

`xlsr1b_lr1e4_v2_raw` sama dengan `xlsr1b_lr1e4_v2`, kecuali label training dan vocabulary diambil dari transkrip asli
(huruf besar, tanda baca, penanda `[..]`, dan disfluency tetap ada; vocabulary 60 token, bukan 29). Checkpoint keduanya
dipilih dengan WER validation resmi. Kedua model di-decode greedy tanpa model bahasa, lalu dinilai dengan empat cara
skoring (referensi dan prediksi diperlakukan sama). WER/CER corpus-level (`colab_train.ipynb` bagian 5; tabel lengkap
di `results/eval/normalisasi_compare.csv`).

| Skoring | Dilatih dengan normalisasi: WER val / test | Tanpa normalisasi: WER val / test | Model final + LM: WER val / test |
|---|---|---|---|
| tanpa normalisasi | 0,4525 / 0,4544 | 0,4826 / 0,4692 | 0,4160 / 0,3923 |
| huruf kecil | 0,4414 / 0,4444 | 0,4756 / 0,4660 | 0,4025 / 0,3805 |
| huruf kecil + tanda baca dibuang | 0,4177 / 0,4204 | 0,4464 / 0,4326 | 0,3775 / 0,3553 |
| **normalisasi resmi** | **0,3986 / 0,4056** | 0,4284 / 0,4229 | **0,3554 / 0,3389** |

CER val / test dengan skoring resmi: 0,1370 / 0,1371 (dengan normalisasi), 0,1408 / 0,1399 (tanpa), dan 0,1273 / 0,1221
(model final).

Pengamatan:

- Melatih dengan label ternormalisasi lebih baik pada **semua** cara skoring, termasuk skoring tanpa normalisasi, padahal
  model itu tidak pernah menulis huruf besar atau tanda baca.
- Dengan skoring resmi, selisihnya 3,0 poin WER di validation dan 1,7 poin di test.
- Cara skoring berpengaruh lebih besar daripada cara melatih: pada model yang sama, skoring resmi memberi WER 4,9–5,3 poin (test)
  lebih rendah daripada skoring tanpa normalisasi (model ternormalisasi dan model final).
- Batasan: satu seed, selisih di test masih dalam rentang ±0,02 yang bisa berupa variasi acak, dan label keduanya berbeda dalam
  dua hal sekaligus (normalisasi teks dan pembuangan disfluency). Skor resmi tetap baris "normalisasi resmi".

Pengamatan lain:

- **Fase keluaran blank.** Di awal fine-tuning model hanya mengeluarkan token blank (WER 1,0). XLS-R dengan lr 3e-4
  keluar dari fase ini di step ±400. wav2vec2-base dengan lr 3e-4 tidak pernah keluar hingga 60 epoch; dengan lr 1e-4
  dan 5e-5 baru keluar di step ±1.600–1.800. [4] juga memakai lr 1e-4 untuk wav2vec2-base.
- **Val loss naik sementara WER turun.** Pada semua run XLS-R, val loss terendah terjadi di step 400–800, sedangkan WER
  terbaik di akhir training (mis. `xlsr300m_baseline`: val loss terendah 0,917 di step 400 dengan WER 0,681; WER
  terbaik 0,5033 di step 1.620 dengan val loss 1,215). Karena itu checkpoint dipilih dengan WER, bukan loss.
- **Run yang mengubah lebih dari satu hal.** `xlsr300m_bs8_e60` mengubah batch, epoch, dan masking sekaligus, sehingga
  tidak dipakai untuk menyimpulkan efek satu variabel. Hasil `xlsr300m_mask0` menunjukkan masking yang dimatikan
  menjelaskan overfitting-nya (train loss 0,001).

## Keterbatasan

- Setiap konfigurasi dijalankan dengan satu seed. Selisih kecil (±0,02, mis. `xlsr300m_e60` vs `xlsr300m_baseline`)
  belum diuji ulang dan sebagian bisa berupa variasi acak. Selisih besar (lr 5e-4, wav2vec2-base) jelas di luar itu.
- Pemilihan model memakai validation yang hanya berisi 4 penutur dan 2 dialek (`docs/data_split.md`).
- Waktu kedua run XLS-R awal dan GPU semua run awal tidak tercatat di log.
- Pada 1B hanya satu learning rate (1e-4) yang dicoba, dan hyperparameter lain diambil dari 300M.
- Selisih antar varian 1B (0,4108–0,4283 pada korpus lama; 0,3887–0,3961 pada korpus `264ae59`) masih dalam rentang
  variasi satu seed, dan pada korpus lama arah selisihnya di test tidak selalu sama dengan di validation.
- Hanya dua konfigurasi 1B yang dilatih ulang pada korpus `264ae59`; skenario lain berasal dari korpus lama.

## Menjalankan ulang

Setiap run dapat dijalankan ulang di GPU dari `config.json`-nya. Hasilnya mirip, tidak identik: operasi GPU (fp16, CTC
loss CUDA) tidak sepenuhnya deterministik, dan run `*_baseline` awal memakai manifest sebelum korpus commit `859ae20`
(train 2 segmen lebih sedikit). Dengan kode sekarang, config run lama akan dilatih pada korpus `264ae59`, jadi hasilnya
tidak akan sama dengan tabel di atas.

```python
from dataclasses import replace
cfg = ExperimentConfig.load("results/runs/xlsr300m_e60/config.json")
cfg = replace(cfg, exp_id=cfg.exp_id + "_rerun")   # exp_id baru agar tidak melanjutkan run lama
train.train(cfg, paths)
```

`train.train` dengan `exp_id` yang sudah ada di `outputs/runs/` akan **melanjutkan** run itu, bukan memulai dari awal.
Run 1B butuh GPU dengan VRAM ±40 GB (A100).

## Referensi

1. A. Baevski, H. Zhou, A. Mohamed, M. Auli. *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech
   Representations.* NeurIPS 2020. arXiv:2006.11477.
2. A. Babu et al. *XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale.* Interspeech 2022.
   arXiv:2111.09296.
3. P. von Platen. *Fine-tuning XLS-R for Multi-Lingual ASR with 🤗 Transformers.* Hugging Face Blog, 2021.
   https://huggingface.co/blog/fine-tune-xlsr-wav2vec2
4. P. von Platen. *Fine-Tune Wav2Vec2 for English ASR with 🤗 Transformers.* Hugging Face Blog, 2021.
   https://huggingface.co/blog/fine-tune-wav2vec2-english
5. T. Ko, V. Peddinti, D. Povey, S. Khudanpur. *Audio Augmentation for Speech Recognition.* Interspeech 2015.
