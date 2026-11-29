# ASR Bahasa Jawa dengan wav2vec 2.0
## Pembangunan Sistem Pengenal Ucapan Bahasa Daerah Indonesia
Proyek ini melakukan fine-tuning wav2vec 2.0 dengan CTC pada korpus bahasa Jawa gabungan K7 dan K3 (20 penutur, ±3,3 jam). 
Model final XLS-R 1B dengan beam search + model bahasa n-gram, dengan pembanding XLS-R 300M dan wav2vec2-base.

Kelompok 7
| Nama | NIM |
|------|-----|
| Muhammad Alfansya | 13523005 |
| Shannon Aurellius Anastasya Lie | 13523019 |
| Dzaky Aurelia Fawwaz | 13523065 |
| Ferdin Arsenarendra Purtadi | 13523117 |
| Naomi Risaka Sitorus | 13523122 |

## Cara Menjalankan

**Google Colab (disarankan, GPU T4).**

1. Buka `main.ipynb` dari repo ini di Colab, pilih runtime GPU.
2. Buat Colab secret `GITHUB_TOKEN` (token GitHub dengan akses baca ke repo ini) dan izinkan untuk notebook. Tanpa
   secret, token diminta lewat kotak input.
3. **Run all.** Repo, paket, model final (±3,9 GB, dari Drive), dan KenLM disiapkan otomatis.

**Lokal.**

```bash
git clone https://github.com/naomirisaka/ASR_Bahasa_Jawa_wav2vec2.git
cd ASR_Bahasa_Jawa_wav2vec2
pip install -r requirements.txt notebook
jupyter notebook main.ipynb
```

Model final diunduh otomatis ke `outputs/runs/` saat Bagian 0 dijalankan. Model 1B butuh RAM besar. Tanpa `kenlm`
(misalnya di Windows) notebook tetap jalan sampai selesai. Hasil beam search + LM dibaca dari
`results/eval/final_lm_predictions.csv` dan demo memakai greedy.

## Struktur

```
├── main.ipynb          alur utama dari data sampai demo
├── colab_train.ipynb   training di Google Colab
├── requirements.txt    daftar library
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
│   ├── lm.py
│   ├── spelling.py
│   └── demo.py
├── data/               manifest, vocab, laporan data
├── tests/
├── docs/
└── results/
    ├── runs/           satu folder per eksperimen
    ├── eval/           tabel, grafik, dan prediksi evaluasi
    └── lm/             model bahasa final (train_2gram.arpa)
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
`corpus/data/`. Kolom `text_norm` menjadi target CTC dan teks model bahasa (tanpa disfluency). Skoring memakai
`text.normalize` pada transkrip asli (kolom `text`).

## Referensi

- Korpus bersama https://github.com/shanlie20/Korpus_Bahasa_Jawa_wav2vec
- Pemeriksaan data `data/reports/data_check.md`
- Pembagian data `docs/data_split.md`
- Model, preprocessing, dan versi library `docs/model.md`

## Model final

`xlsr1b_lr1e4_sp_e60_v2` adalah XLS-R 1B yang di-fine-tune 60 epoch dengan speed perturbation (lr 1e-4, batch efektif 16,
`mask_time_prob` 0,05) pada korpus commit `264ae59`, di-decode dengan beam search dan model bahasa 2-gram (KenLM) dari
transkrip training saja (alpha 0,7, beta 2,0). Model, model bahasa, alpha, dan beta dipilih dengan WER validation.

| | WER test | CER test |
|---|---|---|
| greedy (tanpa LM) | 0,3845 | 0,1296 |
| beam search + LM (hasil akhir) | **0,3389** | 0,1221 |

Pembanding, yaitu `xlsr1b_lr1e4_v2` (30 epoch, tanpa speed perturbation) 0,4056 greedy dan 0,3518 dengan LM. Dengan tambahan teks
Wikipedia bahasa Jawa (data di luar korpus, hanya pembanding), model final mendapat 0,3312. Hasil run sebelum korpus
`264ae59` (misalnya 0,3682) memakai referensi test yang berbeda, jadi tidak sebanding. Rincian ada di `docs/model.md`
Bab 4.5.

| Isi | Link |
|---|---|
| Model final (`best/`, ±3,9 GB) | https://drive.google.com/drive/folders/16Jig5c4ZAp_BjppxS4tgzY_JaaEK048A |
| Model bahasa (`train_2gram.arpa`, 0,3 MB) | ada di repo pada `results/lm/train_2gram.arpa` |
| Model 300M korpus lama (`best/`, 1,26 GB, untuk demo) | https://drive.google.com/drive/folders/1BklS_ImNPg769f0H4H-9UeM6VU6UhKhO |
| Semua run eksperimen | https://drive.google.com/drive/folders/1rnFssfSh4kLLMMvhFvFZjsKxd6KlY4yR |

Folder `best/` tidak ada di GitHub. `main.ipynb` mengunduhnya ke `outputs/runs/xlsr1b_lr1e4_sp_e60_v2/best`. Unduhan
manual ke path yang sama juga bisa.

## Demo

Demo memakai model final bila `outputs/runs/xlsr1b_lr1e4_sp_e60_v2/best` ada (lihat tabel link di atas). Bila tidak ada, demo
memakai XLS-R 300M di `results/runs/xlsr300m_e60/best` (korpus lama). Decoding memakai beam search + model bahasa bila
`kenlm` dan `pyctcdecode` terpasang (di Linux atau Colab), selain itu greedy.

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
| `python src/demo.py --no-lm` | decoding greedy |
| `python src/demo.py --lm <file.arpa>` | pakai model bahasa lain |
| `python src/demo.py --alpha <a> --beta <b>` | ubah bobot model bahasa dan bonus kata |
| `python src/demo.py --web --share` | link publik sementara, untuk mikrofon lewat browser dari Colab |

Semua paket yang dibutuhkan demo sudah ada di `requirements.txt`.

**Memakai model lain.** Contohnya.

```bash
python src/demo.py --model outputs/runs/xlsr1b_lr1e4_sp_e60_v2/best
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
