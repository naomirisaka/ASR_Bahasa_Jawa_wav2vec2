# Fine-tuning dan Eksperimen

Catatan fine-tuning wav2vec 2.0 dengan CTC: lingkungan komputasi, metode, konfigurasi final, daftar run beserta waktu
training, dan hasil eksperimen. Kode: `src/train.py`, notebook training: `colab_train.ipynb`, ringkasan tanpa GPU:
`main.ipynb` Bagian 5. `config.json` dan `log_history.json` setiap run ada di `results/runs/<exp_id>/`. Model hasil
fine-tuning: lihat README, bagian "Model hasil fine-tuning".

## Lingkungan

- Google Colab Pro, GPU NVIDIA A100-SXM4 40 GB. Versi library: `docs/model.md` Bab 4.3 (transformers 5.22.1,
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
| Data | train 849 segmen (segmen > 20 s dibuang), validation 276 segmen |
| Evaluasi | WER dan CER validation setiap 200 step (normalisasi `text.normalize`, corpus-level dengan `jiwer`) |
| Pemilihan checkpoint | WER validation terendah (`load_best_model_at_end`, `metric_for_best_model="wer"`); test tidak dipakai |
| Seed | 42 |

## Konfigurasi model final

Model final **`xlsr300m_e60`**: WER validation **0,4853**, CER validation **0,1632**.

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

Default `ExperimentConfig` tetap 30 epoch agar `xlsr300m_baseline` dapat direproduksi; model final didefinisikan
eksplisit di sel `xlsr300m_e60` pada `colab_train.ipynb`.

## Daftar run

Validation 276 segmen. Pengaturan yang tidak tercantum sama untuk semua run (lihat Metode fine-tuning).

| exp_id | Checkpoint | lr | Batch × accum | Epoch | `mask_time_prob` | Lainnya | Total step | WER val (step) | CER val | Train loss akhir | Waktu |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **`xlsr300m_e60`** | XLS-R 300M | 3e-4 | 8 × 2 | 60 | 0,05 | | 3.240 | **0,4853** (3.200) | **0,1632** | 0,074 | 85 mnt |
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
`xlsr300m_baseline` (tidak memengaruhi kecepatan), `xlsr300m_baseline` diperkirakan juga ±43 mnt di A100.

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

## Menjalankan ulang

Setiap run dapat dijalankan ulang di GPU dari `config.json`-nya. Hasilnya mirip, tidak identik: operasi GPU (fp16, CTC
loss CUDA) tidak sepenuhnya deterministik, dan run `*_baseline` awal memakai manifest sebelum korpus commit `859ae20`
(train 2 segmen lebih sedikit).

```python
from dataclasses import replace
cfg = ExperimentConfig.load("results/runs/xlsr300m_e60/config.json")
cfg = replace(cfg, exp_id=cfg.exp_id + "_rerun")   # exp_id baru agar tidak melanjutkan run lama
train.train(cfg, paths)
```

`train.train` dengan `exp_id` yang sudah ada di `outputs/runs/` akan **melanjutkan** run itu, bukan memulai dari awal.

## Referensi

1. A. Baevski, H. Zhou, A. Mohamed, M. Auli. *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech
   Representations.* NeurIPS 2020. arXiv:2006.11477.
2. A. Babu et al. *XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale.* Interspeech 2022.
   arXiv:2111.09296.
3. P. von Platen. *Fine-tuning XLS-R for Multi-Lingual ASR with 🤗 Transformers.* Hugging Face Blog, 2021.
   https://huggingface.co/blog/fine-tune-xlsr-wav2vec2
4. P. von Platen. *Fine-Tune Wav2Vec2 for English ASR with 🤗 Transformers.* Hugging Face Blog, 2021.
   https://huggingface.co/blog/fine-tune-wav2vec2-english
