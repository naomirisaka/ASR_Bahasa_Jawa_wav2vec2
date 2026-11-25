"""Data: baca korpus gabungan K7+K3, periksa, dan buat manifest train/val/test.  [Anggota 1]

Alur:
    load_metadata() + load_annotations() + probe_audio()
        -> build_utterances()  -> (manifest, dropped)
        -> save_manifests()    -> data/manifests/{train,val,test}.csv + manifest_info.json
        -> write_data_report() -> data/reports/data_check.md

Anggota lain cukup memakai ``load_manifest(paths, "train")`` / ``to_hf_dataset(...)``.
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import pandas as pd
import soundfile as sf

from structs import TARGET_SR, Paths, Utterance
from text import normalize_for_training

SPLITS = ("train", "val", "test")

# Kebijakan filter segmen (dicatat di manifest_info.json dan laporan)
MIN_SEGMENT_S = 0.5        # segmen lebih pendek dari ini dibuang (terlalu pendek untuk dipelajari)
END_TOLERANCE_S = 0.10     # end boleh melewati durasi file asli sejauh ini, lalu dipotong ke durasi file
CTC_FRAMES_PER_S = 50      # wav2vec 2.0: 1 frame keluaran per 320 sampel pada 16 kHz
SUSPICIOUS_CPS = 20.0      # karakter/detik di atas ini ditandai untuk dicek manual (bukan dibuang)


# ---------------------------------------------------------------------------
# Baca sumber
# ---------------------------------------------------------------------------
def corpus_commit(paths: Paths) -> str:
    """Hash commit korpus yang disalin, dibaca dari corpus/SOURCE.md."""
    source = paths.corpus / "SOURCE.md"
    if source.exists():
        m = re.search(r"`([0-9a-f]{40})`", source.read_text(encoding="utf-8"))
        if m:
            return m.group(1)
    return "unknown"


def load_metadata(paths: Paths) -> pd.DataFrame:
    """metadata.csv + kolom ``split`` dari split.csv. Satu baris per file audio."""
    meta = pd.read_csv(paths.metadata_csv, dtype=str, keep_default_na=False)
    meta["duration_s"] = meta["duration_s"].astype(float)
    split = pd.read_csv(paths.split_csv, dtype=str)
    meta = meta.merge(split[["path", "split"]], on="path", how="left", validate="one_to_one")
    return meta


def load_annotations(paths: Paths) -> pd.DataFrame:
    """Gabungkan K3_annotation.csv dan K7_annotation.csv ke satu skema. Satu baris per segmen.

    Kolom: kelompok, file_asli, seg, start, end, text, language, events, notes.
    """
    k3 = pd.read_csv(paths.annotation_dir / "K3_annotation.csv", dtype=str, keep_default_na=False)
    k7 = pd.read_csv(paths.annotation_dir / "K7_annotation.csv", dtype=str, keep_default_na=False)
    k3 = pd.DataFrame({
        "kelompok": "K3", "file_asli": k3["file_name"], "seg": k3["segment"],
        "start": k3["start_time"], "end": k3["end_time"], "text": k3["transcript_result"],
        "language": k3["language"], "events": k3["events"], "notes": k3["additional_notes"],
    })
    k7 = pd.DataFrame({
        "kelompok": "K7", "file_asli": k7["File"], "seg": k7["Seg"],
        "start": k7["Start (s)"], "end": k7["End (s)"], "text": k7["Transkrip"],
        "language": k7["Language"], "events": k7["Event Label"], "notes": k7["Catatan"],
    })
    ann = pd.concat([k3, k7], ignore_index=True)
    ann["seg"] = pd.to_numeric(ann["seg"], errors="coerce").astype("Int64")  # bisa kosong di annotation
    ann["start"] = ann["start"].astype(float)
    ann["end"] = ann["end"].astype(float)
    ann["events"] = ann["events"].str.strip().replace("", "none")
    # Nomor segmen untuk utt_id diambil dari urutan waktu, bukan kolom seg (yang bisa kosong/ganda).
    ann = ann.sort_values(["kelompok", "file_asli", "start"]).reset_index(drop=True)
    ann["seg_idx"] = ann.groupby(["kelompok", "file_asli"]).cumcount() + 1
    return ann


def probe_audio(paths: Paths, meta: pd.DataFrame) -> pd.DataFrame:
    """Baca header setiap WAV. Kolom: path, readable, sample_rate, channels, subtype, actual_duration, error."""
    rows = []
    for rel in meta["path"]:
        try:
            info = sf.info(str(paths.corpus_data / rel))
            rows.append({"path": rel, "readable": True, "sample_rate": info.samplerate,
                         "channels": info.channels, "subtype": info.subtype,
                         "actual_duration": info.duration, "error": ""})
        except Exception as exc:  # file rusak/kosong
            rows.append({"path": rel, "readable": False, "sample_rate": 0, "channels": 0,
                         "subtype": "", "actual_duration": 0.0, "error": str(exc).splitlines()[0]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Pemeriksaan tingkat file
# ---------------------------------------------------------------------------
def check_files(paths: Paths, meta: pd.DataFrame, probe: pd.DataFrame, ann: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Masalah per file. Setiap value adalah DataFrame (kosong = tidak ada masalah)."""
    on_disk = {p.relative_to(paths.corpus_data).as_posix() for p in (paths.corpus_data / "audio").rglob("*.wav")}
    in_meta = set(meta["path"])
    split = pd.read_csv(paths.split_csv, dtype=str)
    ann_files = set(zip(ann["kelompok"], ann["file_asli"]))
    meta_files = set(zip(meta["kelompok"], meta["file_asli"]))
    spk_splits = meta.groupby("speaker_id")["split"].nunique()
    p = probe.merge(meta[["path", "duration_s"]], on="path")
    p["duration_diff"] = (p["actual_duration"] - p["duration_s"]).round(2)
    a = ann.copy()
    a["prev_end"] = a.groupby(["kelompok", "file_asli"])["end"].shift()
    seg_cols = ["kelompok", "file_asli", "seg", "start", "end"]

    return {
        "Di metadata tetapi tidak ada di disk": pd.DataFrame({"path": sorted(in_meta - on_disk)}),
        "Ada di disk tetapi tidak di metadata": pd.DataFrame({"path": sorted(on_disk - in_meta)}),
        "Path metadata dan split.csv tidak sama": pd.DataFrame({"path": sorted(in_meta ^ set(split["path"]))}),
        "File audio tidak bisa dibaca": probe.loc[~probe["readable"], ["path", "error"]],
        "Format bukan 16 kHz / mono / PCM_16": probe.loc[
            probe["readable"] & ((probe["sample_rate"] != TARGET_SR) | (probe["channels"] != 1)
                                 | (probe["subtype"] != "PCM_16")),
            ["path", "sample_rate", "channels", "subtype"]],
        "duration_s di metadata beda > 0,5 s dari durasi asli": p.loc[
            p["readable"] & (p["duration_diff"].abs() > 0.5), ["path", "duration_s", "actual_duration", "duration_diff"]],
        "File tanpa annotation": pd.DataFrame(sorted(meta_files - ann_files), columns=["kelompok", "file_asli"]),
        "Annotation tanpa file di metadata": pd.DataFrame(sorted(ann_files - meta_files), columns=["kelompok", "file_asli"]),
        "Penutur muncul di lebih dari satu split": spk_splits[spk_splits > 1].rename("n_split").reset_index(),
        "Nomor segmen kosong di annotation": a.loc[a["seg"].isna(), seg_cols],
        "Nomor segmen ganda dalam satu file": a.loc[
            a["seg"].notna() & a.duplicated(["kelompok", "file_asli", "seg"], keep=False), seg_cols],
        "Segmen tumpang tindih dengan segmen sebelumnya": a.loc[a["start"] < a["prev_end"] - 0.01, seg_cols + ["prev_end"]],
        "Transkrip kosong": a.loc[a["text"].str.strip() == "", seg_cols],
    }


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
def build_utterances(paths: Paths, meta: pd.DataFrame | None = None, ann: pd.DataFrame | None = None,
                     probe: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Buat tabel segmen. Return ``(manifest, dropped, flagged)``.

    - manifest: segmen yang dipakai, kolom = ``Utterance.columns()``
    - dropped : segmen yang dibuang + kolom ``reason``
    - flagged : segmen yang dipakai tetapi perlu dicek manual + kolom ``reason``
    """
    meta = load_metadata(paths) if meta is None else meta
    ann = load_annotations(paths) if ann is None else ann
    probe = probe_audio(paths, meta) if probe is None else probe

    df = ann.merge(meta, on=["kelompok", "file_asli"], how="inner", validate="many_to_one")
    df = df.merge(probe[["path", "readable", "sample_rate", "actual_duration"]], on="path", how="left")
    df["utt_id"] = df["kelompok"] + "_" + df["file_asli"].str.replace(".wav", "", regex=False) \
        + "_s" + df["seg_idx"].map("{:03d}".format)

    # potong end yang sedikit melewati durasi file
    over = (df["end"] > df["actual_duration"]) & (df["end"] <= df["actual_duration"] + END_TOLERANCE_S)
    df.loc[over, "end"] = df.loc[over, "actual_duration"]
    df["duration"] = (df["end"] - df["start"]).round(3)
    df["text_norm"] = df["text"].map(normalize_for_training)  # label training; skoring memakai text.normalize(text)
    n_labels = df["text_norm"].str.len()
    n_frames = (df["duration"] * CTC_FRAMES_PER_S).astype(int)

    reasons = pd.Series("", index=df.index)

    def mark(cond, reason):
        reasons[cond & (reasons == "")] = reason

    mark(~df["readable"].fillna(False).astype(bool), "file audio tidak bisa dibaca")
    mark(df["end"] > df["actual_duration"], "end melewati durasi file audio")
    mark(df["duration"] < MIN_SEGMENT_S, f"segmen < {MIN_SEGMENT_S} s")
    mark(df["text_norm"] == "", "transkrip kosong setelah normalisasi")
    mark(n_labels >= n_frames, "teks lebih panjang dari jumlah frame CTC")

    cps = n_labels / df["duration"].where(df["duration"] > 0)
    flags = pd.Series("", index=df.index)
    flags[cps > SUSPICIOUS_CPS] = f"> {SUSPICIOUS_CPS:g} karakter/detik (cek batas segmen)"
    flags[(flags == "") & df["text"].str.contains(r"\d", regex=True)] = "berisi angka (cek bacaan lisan)"
    flags[(flags == "") & df["text"].str.contains(r"\[|<", regex=True)] = "berisi penanda non-ujaran"

    df["sample_rate"] = df["sample_rate"].fillna(0).astype(int)
    keep = reasons == ""
    manifest = df.loc[keep, Utterance.columns()].sort_values("utt_id").reset_index(drop=True)
    dropped = df.loc[~keep, ["utt_id", "path", "start", "end", "duration", "text"]].assign(reason=reasons[~keep])
    flagged = df.loc[keep & (flags != ""), ["utt_id", "path", "start", "end", "duration", "text"]] \
        .assign(reason=flags[keep & (flags != "")])
    return manifest, dropped.reset_index(drop=True), flagged.reset_index(drop=True)


def save_manifests(manifest: pd.DataFrame, paths: Paths, dropped: pd.DataFrame | None = None) -> dict:
    """Tulis data/manifests/{train,val,test}.csv dan manifest_info.json. Return isi manifest_info."""
    paths.manifests.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        manifest[manifest["split"] == split].to_csv(paths.manifest_csv(split), index=False, encoding="utf-8")
    info = {
        "created": date.today().isoformat(),
        "corpus_commit": corpus_commit(paths),
        "audio_root": "corpus/data (kolom path relatif terhadap folder ini)",
        "filters": {"min_segment_s": MIN_SEGMENT_S, "end_tolerance_s": END_TOLERANCE_S,
                    "ctc_frames_per_s": CTC_FRAMES_PER_S},
        "text_norm": "text.normalize_for_training: KESEPAKATAN poin 3 + hapus penanda [..] + lebur diakritik + buang disfluency (label training saja; skoring memakai text.normalize pada kolom text)",
        "counts": {s: {"utterances": int((manifest["split"] == s).sum()),
                       "hours": round(float(manifest.loc[manifest["split"] == s, "duration"].sum()) / 3600, 3),
                       "speakers": int(manifest.loc[manifest["split"] == s, "speaker_id"].nunique())}
                   for s in SPLITS},
        "dropped": int(len(dropped)) if dropped is not None else None,
    }
    (paths.manifests / "manifest_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def load_manifest(paths: Paths, split: str) -> pd.DataFrame:
    """Baca manifest satu split. Kolom = ``Utterance.columns()``."""
    return pd.read_csv(paths.manifest_csv(split), dtype={"topic_id": str}, keep_default_na=False)


def iter_utterances(df: pd.DataFrame):
    """Iterasi manifest sebagai objek ``Utterance``."""
    for row in df.itertuples(index=False):
        yield Utterance.from_row(row)


def to_hf_dataset(df: pd.DataFrame, paths: Paths):
    """Manifest -> ``datasets.Dataset`` dengan kolom tambahan ``audio_path`` (path absolut).

    Audio TIDAK dimuat di sini; muat per segmen dengan ``audio.load_segment`` di ``.map()``
    karena satu file berisi banyak segmen.
    """
    from datasets import Dataset

    out = df.copy()
    out["audio_path"] = out["path"].map(lambda p: str(paths.corpus_data / p))
    return Dataset.from_pandas(out, preserve_index=False)


# ---------------------------------------------------------------------------
# Ringkasan dan laporan
# ---------------------------------------------------------------------------
def speaker_table(manifest: pd.DataFrame) -> pd.DataFrame:
    """Ringkasan per penutur (bahan Lampiran C dan analisis per penutur)."""
    return (manifest.groupby(["split", "speaker_id", "kelompok", "gender", "dialek"], as_index=False)
            .agg(segmen=("utt_id", "count"), menit=("duration", lambda s: round(s.sum() / 60, 1)))
            .sort_values(["split", "speaker_id"]).reset_index(drop=True))


def split_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    """Jumlah penutur, file, segmen, dan durasi per split."""
    g = manifest.groupby("split")
    out = pd.DataFrame({
        "penutur": g["speaker_id"].nunique(),
        "file": g["path"].nunique(),
        "segmen": g["utt_id"].count(),
        "jam": (g["duration"].sum() / 3600).round(2),
        "rata2_segmen_s": g["duration"].mean().round(1),
        "maks_segmen_s": g["duration"].max().round(1),
    })
    return out.reindex([s for s in SPLITS if s in out.index])


def _md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_Tidak ada._\n"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |")
    return "\n".join(lines) + "\n"


def write_data_report(paths: Paths, file_issues: dict[str, pd.DataFrame], manifest: pd.DataFrame,
                      dropped: pd.DataFrame, flagged: pd.DataFrame, extra_sections: dict[str, str] | None = None) -> Path:
    """Tulis data/reports/data_check.md dan speakers.csv."""
    paths.reports.mkdir(parents=True, exist_ok=True)
    parts = [
        "# Laporan Pemeriksaan Data\n",
        f"Dibuat {date.today().isoformat()} dari korpus commit `{corpus_commit(paths)}` "
        "oleh `data.write_data_report` (main.ipynb bagian 1). Jangan diedit manual.\n",
        "## Ringkasan per split\n", _md_table(split_summary(manifest).reset_index()),
        "## Pemeriksaan file\n",
    ]
    for title, df in file_issues.items():
        status = "OK" if df.empty else f"{len(df)} temuan"
        parts.append(f"### {title}: {status}\n")
        if not df.empty:
            parts.append(_md_table(df))
    parts += [f"## Segmen yang dibuang ({len(dropped)})\n", _md_table(dropped),
              f"## Segmen yang perlu dicek manual ({len(flagged)})\n",
              "Segmen ini tetap dipakai. Dengarkan audionya dan pastikan transkrip serta batas segmennya benar.\n",
              _md_table(flagged)]
    for title, body in (extra_sections or {}).items():
        parts += [f"## {title}\n", body if body.endswith("\n") else body + "\n"]
    out = paths.reports / "data_check.md"
    out.write_text("\n".join(parts), encoding="utf-8")
    speaker_table(manifest).to_csv(paths.reports / "speakers.csv", index=False)
    return out
