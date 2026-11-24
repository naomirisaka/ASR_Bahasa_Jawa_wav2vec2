# ASR Bahasa Jawa dengan wav2vec 2.0
## Pembangunan Sistem Pengenal Ucapan Bahasa Daerah Indonesia
Proyek ini melakukan fine-tuning wav2vec 2.0 dengan CTC pada korpus bahasa Jawa gabungan K7 dan K3 (20 penutur, ±3,3 jam). 
Model final XLS-R 1B dengan beam search + model bahasa n-gram; pembandingnya XLS-R 300M dan wav2vec2-base.

Kelompok 7
| Nama | NIM |
|------|-----|
| Muhammad Alfansya | 13523005 |
| Shannon Aurellius Anastasya Lie | 13523019 |
| Dzaky Aurelia Fawwaz | 13523065 |
| Ferdin Arsenarendra Purtadi | 13523117 |
| Naomi Risaka Sitorus | 13523122 |

## Cara Menjalankan

```bash
git clone https://github.com/naomirisaka/ASR_Bahasa_Jawa_wav2vec2.git
cd ASR_Bahasa_Jawa_wav2vec2
pip install -r requirements.txt
jupyter notebook main.ipynb
```

Jalankan Bagian 0 di `main.ipynb` lebih dulu. Setelah itu tiap bagian bisa berjalan sendiri karena hasilnya
tersimpan ke file. Di Colab atau Kaggle, pakai sel pertama notebook untuk clone dan install.

## Struktur

```
├── main.ipynb          alur utama dari data sampai demo
├── colab_train.ipynb   training di Google Colab
├── corpus/             korpus bersama K7 dan K3 (read-only)
├── src/
│   ├── structs.py
│   ├── data.py
│   ├── text.py
│   ├── audio.py
│   ├── model.py
│   ├── train.py
│   ├── metrics.py
│   ├── infer.py
│   └── demo.py
├── data/               manifest, vocab, laporan data
├── tests/
├── docs/
└── results/runs/       satu folder per eksperimen
```

## Alur data

```
corpus/ (metadata.csv, split.csv, annotation/*.csv, audio/*.wav)
  └─ data.build_utterances ─> data/manifests/{train,val,test}.csv      satu baris = satu Utterance (segmen ujaran)
       └─ audio.load_segment ─> waveform 16 kHz
            └─ model + train ─> outputs/runs/<exp_id>/
                 └─ infer.predict_manifest ─> list[Prediction]
                      └─ metrics.corpus_scores ─> EvalResult (WER, CER)
```

Satu segmen adalah potongan `start` sampai `end` dari annotation. Kolom `path` di manifest relatif terhadap
`corpus/data/`. Kolom `text_norm` menjadi target CTC dan acuan skoring.

## Referensi

- Korpus bersama https://github.com/shanlie20/Korpus_Bahasa_Jawa_wav2vec
- Pemeriksaan data `data/reports/data_check.md`
- Pembagian data `docs/data_split.md`
- Model, preprocessing, dan versi library `docs/model.md`

## Model final

`xlsr1b_lr1e4` adalah XLS-R 1B yang di-fine-tune 30 epoch (lr 1e-4, batch efektif 16, `mask_time_prob` 0,05),
di-decode dengan beam search dan model bahasa 3-gram (KenLM) dari transkrip training saja (alpha 0,3, beta −1,0).

| | WER test | CER test |
|---|---|---|
| greedy (tanpa LM) | 0,4178 | 0,1348 |
| beam search + LM (hasil akhir) | **0,3682** | 0,1271 |

Pembanding: `xlsr300m_e60` (XLS-R 300M, 60 epoch) 0,4928 greedy dan 0,4385 dengan LM. Rincian ada di `docs/model.md`.

| Isi | Link |
|---|---|
| Model final 1B (`best/`, 3,85 GB) | https://drive.google.com/drive/folders/1rDlaU4IBZ22TgkT0N3U0mJqkq1M2ywBz |
| Model bahasa (`train_3gram.arpa`, 0,8 MB) | https://drive.google.com/file/d/1E61upSjc4nG9wBHX37BG0QE6QNyTzs1L/view |
| Model 300M (`best/`, 1,26 GB, lebih ringan) | https://drive.google.com/drive/folders/1BklS_ImNPg769f0H4H-9UeM6VU6UhKhO |
| Semua run eksperimen | https://drive.google.com/drive/folders/1rnFssfSh4kLLMMvhFvFZjsKxd6KlY4yR |

Folder `best/` dan file LM tidak ada di GitHub. Di Colab, `main.ipynb` memakai folder Drive `asr_jawa/outputs/`
(`outputs/runs/xlsr1b_lr1e4/best` dan `outputs/lm/train_3gram.arpa`) tanpa mengunduh ulang. Di komputer lokal, salin
kedua item itu ke path yang sama di root repo. Model 1B butuh RAM besar, jadi Colab lebih praktis.

## Demo

Secara default demo memakai model 300M di `results/runs/xlsr300m_e60/best` (unduh dari tabel di atas), dengan decoding greedy.
Beam search + LM dan model 1B dipakai di `main.ipynb` Bagian 6 dan 8.

```bash
python src/demo.py
```

Model dimuat sekali, lalu menu tampil.

```
1) Live demo dengan mikrofon
2) Input path file audio
q) Keluar
```

Pada mode mikrofon, tekan Enter untuk mulai merekam dan Enter lagi untuk berhenti. Pada mode file, ketik path
file audio. Sample rate dan jumlah kanal bebas karena `infer` mengubahnya ke 16 kHz mono.

| Perintah | Fungsi |
|---|---|
| `python src/demo.py --web` | antarmuka web Gradio |
| `python src/demo.py --model <folder>` | pakai folder model lain |

Semua paket yang dibutuhkan demo sudah ada di `requirements.txt`.

**Memakai model lain.** Contohnya.

```bash
python src/demo.py --model results/runs/xlsr300m_lr1e4/best
```

Folder yang diberikan harus berisi `config.json`, `model.safetensors`, `vocab.json`, `processor_config.json`, dan
`tokenizer_config.json`. Folder `best/` tidak ada di GitHub, jadi unduh dulu dari link "Semua run eksperimen" di
atas. Run yang hanya berisi `config.json` dan `log_history.json` belum bisa dipakai.

## Tes

Tes memakai model kecil acak dan audio sintetis.

```bash
pip install pytest
python -m pytest tests -q
```
