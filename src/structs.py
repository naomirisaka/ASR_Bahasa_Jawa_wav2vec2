"""Struktur data bersama untuk seluruh pipeline.

Semua anggota memakai struct di file ini supaya format data antar-tahap sama:

    corpus/ ──(data.py)──> Utterance (manifest CSV) ──(audio.py, model.py)──> training (train.py)
                                                     ──(infer.py)──> Prediction ──(metrics.py)──> EvalResult

Ubah struct di sini hanya lewat kesepakatan kelompok, karena manifest dan kode lain bergantung padanya.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

TARGET_SR = 16_000  # KESEPAKATAN poin 1: WAV 16 kHz, mono, 16-bit


# ---------------------------------------------------------------------------
# Lokasi folder
# ---------------------------------------------------------------------------
@dataclass
class Paths:
    """Semua lokasi folder proyek. Buat dengan ``Paths.from_root()``.

    ``corpus`` bisa diarahkan ke tempat lain (misalnya Google Drive di Colab) tanpa mengubah kode lain.
    """

    root: Path
    corpus: Path

    @classmethod
    def from_root(cls, root: str | Path | None = None, corpus: str | Path | None = None) -> "Paths":
        root = Path(root or Path.cwd()).resolve()
        return cls(root=root, corpus=Path(corpus).resolve() if corpus else root / "corpus")

    # Korpus (salinan read-only, lihat corpus/SOURCE.md)
    @property
    def corpus_data(self) -> Path:  # kolom `path` di metadata dan manifest relatif terhadap folder ini
        return self.corpus / "data"

    @property
    def metadata_csv(self) -> Path:
        return self.corpus_data / "metadata.csv"

    @property
    def split_csv(self) -> Path:
        return self.corpus_data / "split.csv"

    @property
    def annotation_dir(self) -> Path:
        return self.corpus / "annotation"

    # Hasil generate (di-commit)
    @property
    def manifests(self) -> Path:
        return self.root / "data" / "manifests"

    @property
    def vocab_json(self) -> Path:
        return self.root / "data" / "vocab.json"

    @property
    def reports(self) -> Path:
        return self.root / "data" / "reports"

    # Hasil training (tidak di-commit)
    @property
    def outputs(self) -> Path:
        return self.root / "outputs"

    def manifest_csv(self, split: str) -> Path:
        return self.manifests / f"{split}.csv"

    def run_dir(self, exp_id: str) -> Path:
        return self.outputs / "runs" / exp_id


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@dataclass
class Utterance:
    """Satu segmen ujaran = satu baris manifest = satu sampel training/evaluasi.

    Audio segmen = file ``path`` dipotong dari ``start`` sampai ``end`` (detik), sesuai annotation
    (KESEPAKATAN poin 2). Audio file asli bisa saja bukan 16 kHz (lihat ``sample_rate``);
    ``audio.load_segment`` yang me-resample.
    """

    utt_id: str          # unik, mis. "K7_S01_T01_001_s003" (kelompok_file_segmen)
    path: str            # relatif terhadap Paths.corpus_data, mis. "audio/K7/S01/S01_T01_001.wav"
    start: float         # detik
    end: float           # detik
    duration: float      # end - start
    text: str            # transkrip asli dari annotation (tidak diubah)
    text_norm: str       # text.normalize_for_training(text): label CTC + teks LM (tanpa disfluency). Skoring: text.normalize(text)
    speaker_id: str      # berprefiks kelompok, mis. "K7_S01"
    kelompok: str        # "K7" / "K3"
    split: str           # "train" / "val" / "test" (dari split.csv)
    gender: str
    dialek: str
    topic_id: str
    environment: str     # dari metadata (per file)
    quality: str         # dari metadata (per file): Good / Acceptable
    events: str          # dari annotation (per segmen): none / breath / laughter / ...
    sample_rate: int     # sample rate file asli

    @classmethod
    def columns(cls) -> list[str]:
        return [f.name for f in fields(cls)]

    @classmethod
    def from_row(cls, row) -> "Utterance":
        """Buat dari satu baris DataFrame manifest (``df.itertuples()`` atau ``df.iloc[i]``)."""
        get = row._asdict().get if hasattr(row, "_asdict") else row.get
        return cls(**{name: get(name) for name in cls.columns()})


# ---------------------------------------------------------------------------
# Eksperimen
# ---------------------------------------------------------------------------
@dataclass
class ExperimentConfig:
    """Konfigurasi satu run fine-tuning. Simpan dengan ``save()`` ke folder run agar tercatat di Lampiran D.

    Nilai default hanya titik awal; Anggota 3 yang menetapkan nilai final.
    Pakai checkpoint *pretrained saja* (bukan yang sudah di-fine-tune ASR).
    """

    exp_id: str
    checkpoint: str = "facebook/wav2vec2-xls-r-300m"  # pembanding: "facebook/wav2vec2-base"
    learning_rate: float = 3e-4
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 2
    num_train_epochs: int = 30
    warmup_ratio: float = 0.1
    weight_decay: float = 0.0
    freeze_feature_encoder: bool = True
    fp16: bool = True
    max_duration_s: float = 20.0      # segmen lebih panjang dibuang saat training (hemat VRAM)
    mask_time_prob: float = 0.05
    layerdrop: float = 0.0
    eval_steps: int = 200
    save_total_limit: int = 2
    seed: int = 42
    notes: str = ""
    extra: dict = field(default_factory=dict)  # parameter tambahan tanpa mengubah struct

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# Hasil
# ---------------------------------------------------------------------------
@dataclass
class Prediction:
    """Hasil inferensi satu ujaran. ``reference``/``hypothesis`` disimpan mentah;
    normalisasi skoring dilakukan di metrics.py dengan text.normalize."""

    utt_id: str
    reference: str
    hypothesis: str


@dataclass
class EvalResult:
    """Skor corpus-level satu eksperimen pada satu split (KESEPAKATAN poin 4)."""

    exp_id: str
    split: str
    wer: float
    cer: float
    n_utts: int
    n_ref_words: int
    n_ref_chars: int
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0

    def to_dict(self) -> dict:
        return asdict(self)
