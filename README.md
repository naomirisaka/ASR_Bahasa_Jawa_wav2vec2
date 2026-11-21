# ASR Bahasa Jawa dengan wav2vec 2.0

Tugas Besar IF4071 Pemrosesan Ucapan Fase 2, Kelompok 7. Sistem ini melakukan fine-tuning wav2vec 2.0 (XLS-R 300M,
dengan wav2vec2-base sebagai pembanding) dengan CTC pada korpus bahasa Jawa gabungan K7 dan K3 (20 penutur, ±3,3 jam).

## Menjalankan

```bash
git clone https://github.com/naomirisaka/ASR_Bahasa_Jawa_wav2vec2.git
cd ASR_Bahasa_Jawa_wav2vec2
pip install -r requirements.txt
jupyter notebook main.ipynb
```

Semua langkah ada di `main.ipynb`. Jalankan **Bagian 0** terlebih dulu. Setelah itu setiap bagian bisa dijalankan
sendiri, karena hasil tiap tahap disimpan ke file. Di Colab/Kaggle, gunakan sel pertama notebook untuk clone dan install.

## Struktur

```
├── colab_train.ipynb     training di Google Colab (Drive, resume otomatis)
├── main.ipynb            alur utama: setup, data, teks, audio, model, training, inferensi, evaluasi, demo
├── corpus/               salinan korpus bersama K7+K3 (read-only, sumber dan commit di corpus/SOURCE.md)
├── src/
│   ├── structs.py        struct bersama: Paths, Utterance, ExperimentConfig, Prediction, EvalResult
│   ├── data.py           pemeriksaan korpus, manifest, ringkasan penutur        (Anggota 1)
│   ├── text.py           normalisasi teks + vocabulary karakter                  (Anggota 1)
│   ├── audio.py          pemuatan segmen, resample, preprocessing audio          (Anggota 2)
│   ├── model.py          processor, model wav2vec2 + CTC, data collator          (Anggota 2)
│   ├── train.py          fine-tuning                                             (Anggota 3)
│   ├── metrics.py        WER/CER corpus-level + analisis kesalahan               (Anggota 4)
│   └── infer.py          inferensi, decoding CTC, demo                           (Anggota 5)
├── data/
│   ├── manifests/        train/val/test.csv + manifest_info.json (dibuat main.ipynb bagian 1)
│   ├── vocab.json        vocabulary karakter CTC (bagian 2)
│   └── reports/          data_check.md, speakers.csv
├── tests/                self-check tanpa GPU: python tests/test_audio_model.py
├── docs/data_split.md    strategi pembagian data dan keterbatasannya
├── docs/model.md         model, preprocessing audio, library dan versi (bahan Bab 3-5)
└── outputs/              checkpoint dan log training (tidak di-commit)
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

- Satu segmen = potongan `start`-`end` dari annotation. Durasi segmen paling panjang 24 detik, jadi tidak
  perlu pemotongan tambahan.
- Kolom `path` di manifest relatif terhadap `corpus/data/`.
- `text_norm` (hasil `text.normalize`) dipakai sebagai target CTC **dan** untuk skoring.

## Aturan kerja kelompok

- Kerjakan logika di file `src/` milikmu. Notebook hanya memanggil fungsi supaya jarang terjadi konflik merge.
- **Kosongkan output notebook sebelum commit** (Kernel → Restart & Clear Output). Output audio dan grafik membuat file besar dan memicu konflik.
- Jangan edit `corpus/`. Perbaikan data dilakukan lewat repositori korpus bersama, lalu disalin ulang (lihat `corpus/SOURCE.md`).
- Ubah `src/structs.py` hanya setelah memberi kabar ke kelompok.
- Satu run training = satu `ExperimentConfig` dengan `exp_id` unik. Konfigurasi tersimpan otomatis di folder run.

## Data dan referensi

- Korpus bersama K7+K3: https://github.com/shanlie20/Korpus_Bahasa_Jawa_wav2vec (aturan di `corpus/KESEPAKATAN.md`)
- Pemeriksaan data terakhir: `data/reports/data_check.md`
- Pembagian data: `docs/data_split.md`
- Model, preprocessing audio, versi library dan checkpoint: `docs/model.md`
- Model hasil fine-tuning: lihat bagian berikut.

## Model hasil fine-tuning

Model final: **`xlsr300m_e60`**, yaitu XLS-R 300M yang di-fine-tune 60 epoch (lr 3e-4, batch efektif 16,
`mask_time_prob` 0,05). WER validation 0,4853, CER validation 0,1632. Konfigurasi lengkap ada di `config.json` run
tersebut.

| Isi | Link |
|---|---|
| Model final (`best/`: bobot ±1,2 GB + processor) | https://drive.google.com/drive/folders/1BklS_ImNPg769f0H4H-9UeM6VU6UhKhO |
| Semua run eksperimen (`config.json`, `log_history.json`, `best/` tiap run) | https://drive.google.com/drive/folders/1rnFssfSh4kLLMMvhFvFZjsKxd6KlY4yR |

Memuat model final, misalnya di Colab:

```python
!gdown -q --folder 1BklS_ImNPg769f0H4H-9UeM6VU6UhKhO -O best_xlsr300m_e60

from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
processor = Wav2Vec2Processor.from_pretrained("best_xlsr300m_e60")
model = Wav2Vec2ForCTC.from_pretrained("best_xlsr300m_e60").eval()
```

Folder `best_xlsr300m_e60` juga bisa langsung dipakai sebagai `model_dir` untuk `infer.load_trained` dan
`train.evaluate_checkpoint`.
