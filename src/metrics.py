from __future__ import annotations

from collections import Counter
from dataclasses import MISSING, fields, is_dataclass
from pathlib import Path
from typing import Any, Iterable

import jiwer
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from structs import EvalResult, Prediction
import text


def _get_field(obj: Any, candidates: tuple[str, ...], default: Any = "") -> Any:
    if isinstance(obj, dict):
        for key in candidates:
            if key in obj and obj[key] is not None:
                return obj[key]
        return default
    for key in candidates:
        if hasattr(obj, key) and getattr(obj, key) is not None:
            return getattr(obj, key)
    return default


def _normalize_pairs(predictions: Iterable[Prediction]) -> pd.DataFrame:
    rows = []
    for item in predictions:
        utt_id = str(_get_field(item, ("utt_id", "id")))
        raw_ref = str(_get_field(item, ("ref", "text_norm", "reference", "target", "text")))
        raw_hyp = str(_get_field(item, ("hyp", "pred", "hypothesis", "prediction", "pred_text")))
        ref_norm = text.normalize(raw_ref)
        hyp_norm = text.normalize(raw_hyp)
        rows.append(
            {
                "utt_id": utt_id,
                "ref_raw": raw_ref,
                "hyp_raw": raw_hyp,
                "ref": ref_norm,
                "hyp": hyp_norm,
            }
        )
    df = pd.DataFrame(rows, columns=["utt_id", "ref_raw", "hyp_raw", "ref", "hyp"])
    # drop pairs with empty normalized reference (jiwer rejects empty references)
    return df[df["ref"].str.len() > 0].reset_index(drop=True)


def _corpus_stats(refs: list[str], hyps: list[str]) -> dict[str, Any]:
    valid = [(r, h) for r, h in zip(refs, hyps) if len(r) > 0]
    if not valid:
        return {
            "wer": float("nan"),
            "cer": float("nan"),
            "n_utterances": 0,
            "n_words": 0,
            "n_chars": 0,
            "word_sub": 0,
            "word_del": 0,
            "word_ins": 0,
            "word_hits": 0,
            "char_sub": 0,
            "char_del": 0,
            "char_ins": 0,
            "char_hits": 0,
        }

    v_refs, v_hyps = map(list, zip(*valid))
    w_out = jiwer.process_words(v_refs, v_hyps)
    c_out = jiwer.process_characters(v_refs, v_hyps)

    return {
        "wer": float(w_out.wer),
        "cer": float(c_out.cer),
        "n_utterances": len(v_refs),
        "n_words": int(w_out.hits + w_out.substitutions + w_out.deletions),
        "n_chars": int(c_out.hits + c_out.substitutions + c_out.deletions),
        "word_sub": int(w_out.substitutions),
        "word_del": int(w_out.deletions),
        "word_ins": int(w_out.insertions),
        "word_hits": int(w_out.hits),
        "char_sub": int(c_out.substitutions),
        "char_del": int(c_out.deletions),
        "char_ins": int(c_out.insertions),
        "char_hits": int(c_out.hits),
    }


def _build_eval_result(exp_id: str, split: str, stats: dict[str, Any]) -> EvalResult:
    if not is_dataclass(EvalResult):
        return EvalResult(exp_id=exp_id, split=split, wer=stats["wer"], cer=stats["cer"])

    candidates = {
        "exp_id": exp_id,
        "split": split,
        "wer": stats["wer"],
        "cer": stats["cer"],
        "n_utterances": stats["n_utterances"],
        "n_segments": stats["n_utterances"],
        "count": stats["n_utterances"],
        "n_words": stats["n_words"],
        "total_words": stats["n_words"],
        "ref_words": stats["n_words"],
        "n_chars": stats["n_chars"],
        "total_chars": stats["n_chars"],
        "ref_chars": stats["n_chars"],
        "substitutions": stats["word_sub"],
        "sub": stats["word_sub"],
        "s": stats["word_sub"],
        "word_sub": stats["word_sub"],
        "deletions": stats["word_del"],
        "del_": stats["word_del"],
        "deletes": stats["word_del"],
        "d": stats["word_del"],
        "word_del": stats["word_del"],
        "insertions": stats["word_ins"],
        "ins": stats["word_ins"],
        "i": stats["word_ins"],
        "word_ins": stats["word_ins"],
        "hits": stats["word_hits"],
        "word_hits": stats["word_hits"],
        "char_substitutions": stats["char_sub"],
        "char_sub": stats["char_sub"],
        "char_deletions": stats["char_del"],
        "char_del": stats["char_del"],
        "char_insertions": stats["char_ins"],
        "char_ins": stats["char_ins"],
        "char_hits": stats["char_hits"],
    }

    kwargs: dict[str, Any] = {}
    for f in fields(EvalResult):
        if f.name in candidates:
            kwargs[f.name] = candidates[f.name]
        elif f.default is MISSING and f.default_factory is MISSING:
            kwargs[f.name] = 0 if f.type in (int, "int") else ""
    return EvalResult(**kwargs)


def corpus_scores(predictions: list[Prediction], exp_id: str = "", split: str = "") -> EvalResult:
    df = _normalize_pairs(predictions)
    stats = _corpus_stats(df["ref"].tolist(), df["hyp"].tolist())
    return _build_eval_result(exp_id=exp_id, split=split, stats=stats)


def per_utterance_table(predictions: list[Prediction], manifest: pd.DataFrame) -> pd.DataFrame:
    df = _normalize_pairs(predictions)
    wers, cers, subs, dels, ins, n_words = [], [], [], [], [], []

    for ref, hyp in zip(df["ref"], df["hyp"]):
        w_out = jiwer.process_words(ref, hyp)
        c_out = jiwer.process_characters(ref, hyp)
        wers.append(float(w_out.wer))
        cers.append(float(c_out.cer))
        subs.append(int(w_out.substitutions))
        dels.append(int(w_out.deletions))
        ins.append(int(w_out.insertions))
        n_words.append(int(w_out.hits + w_out.substitutions + w_out.deletions))

    df["wer"] = wers
    df["cer"] = cers
    df["sub"] = subs
    df["del"] = dels
    df["ins"] = ins
    df["n_words"] = n_words

    meta_cols = [c for c in manifest.columns if c not in df.columns or c == "utt_id"]
    return df.merge(manifest[meta_cols], on="utt_id", how="left")


# wer/cer corpus-level for each column such as speaker_id, dialect, etc
def scores_by(predictions: list[Prediction], manifest: pd.DataFrame, column: str) -> pd.DataFrame:
    merged = per_utterance_table(predictions, manifest)
    if column not in merged.columns:
        raise ValueError(f"Column '{column}' not found in manifest.")

    merged[column] = merged[column].fillna("unknown").astype(str)
    rows = []
    for val, grp in merged.groupby(column, dropna=False):
        stats = _corpus_stats(grp["ref"].tolist(), grp["hyp"].tolist())
        rows.append(
            {
                column: val,
                "n_utterances": stats["n_utterances"],
                "n_words": stats["n_words"],
                "wer": stats["wer"],
                "cer": stats["cer"],
                "sub": stats["word_sub"],
                "del": stats["word_del"],
                "ins": stats["word_ins"],
            }
        )
    return pd.DataFrame(rows).sort_values("wer", ascending=True).reset_index(drop=True)


# compare wer/cer + avg + std dev experiments 
def compare_experiments(
    exp_predictions: dict[str, list[Prediction]],
    manifest: pd.DataFrame,
    unit_col: str = "speaker_id",
) -> pd.DataFrame:
    rows = []
    for exp_id, preds in exp_predictions.items():
        merged = per_utterance_table(preds, manifest)
        overall = _corpus_stats(merged["ref"].tolist(), merged["hyp"].tolist())

        unit_wers, unit_cers = [], []
        if unit_col in merged.columns:
            for _, grp in merged.groupby(unit_col):
                u_stats = _corpus_stats(grp["ref"].tolist(), grp["hyp"].tolist())
                unit_wers.append(u_stats["wer"])
                unit_cers.append(u_stats["cer"])

        rows.append(
            {
                "exp_id": exp_id,
                "n_utterances": overall["n_utterances"],
                "corpus_wer": overall["wer"],
                "corpus_cer": overall["cer"],
                f"mean_{unit_col}_wer": float(np.mean(unit_wers)) if unit_wers else np.nan,
                f"std_{unit_col}_wer": float(np.std(unit_wers, ddof=1)) if len(unit_wers) > 1 else 0.0,
                f"mean_{unit_col}_cer": float(np.mean(unit_cers)) if unit_cers else np.nan,
                f"std_{unit_col}_cer": float(np.std(unit_cers, ddof=1)) if len(unit_cers) > 1 else 0.0,
                "sub": overall["word_sub"],
                "del": overall["word_del"],
                "ins": overall["word_ins"],
            }
        )
    return pd.DataFrame(rows).sort_values("corpus_wer", ascending=True).reset_index(drop=True)


# compare w k3's 
def compare_with_partner(
    k7_summary: pd.DataFrame,
    partner_rows: list[dict[str, Any]],
) -> pd.DataFrame:
    k7_df = k7_summary[["exp_id", "corpus_wer", "corpus_cer"]].copy()
    k7_df.insert(0, "kelompok", "K7 (wav2vec 2.0)")
    k7_df = k7_df.rename(columns={"exp_id": "model", "corpus_wer": "wer", "corpus_cer": "cer"})

    if not partner_rows:
        return k7_df
    k3_df = pd.DataFrame(partner_rows)
    return pd.concat([k7_df, k3_df], ignore_index=True).sort_values("wer", ascending=True).reset_index(drop=True)


def select_examples(per_utt: pd.DataFrame, n_each: int = 2) -> pd.DataFrame:
    valid = per_utt[per_utt["n_words"] >= 4].sort_values("wer", ascending=True).reset_index(drop=True)
    if valid.empty:
        valid = per_utt.sort_values("wer", ascending=True).reset_index(drop=True)

    best = valid.head(n_each).assign(category="Accurate")
    mid_start = max(0, len(valid) // 2 - n_each // 2)
    mid = valid.iloc[mid_start : mid_start + n_each].assign(category="Medium")
    worst = valid.tail(n_each).assign(category="Difficult")

    cols = [
        c
        for c in ["category", "utt_id", "path", "start", "end", "speaker_id", "dialect", "quality", "events", "ref", "hyp", "wer", "cer"]
        if c in valid.columns
    ]
    return pd.concat([best, mid, worst], ignore_index=True)[cols]


# extract words frequently affected by subtitution, deletion, n insertions from all splits
def frequent_word_errors(per_utt: pd.DataFrame, top_k: int = 15) -> dict[str, pd.DataFrame]:
    sub_counts: Counter[tuple[str, str]] = Counter()
    del_counts: Counter[str] = Counter()
    ins_counts: Counter[str] = Counter()

    valid = per_utt[per_utt["ref"].str.len() > 0]
    out = jiwer.process_words(valid["ref"].tolist(), valid["hyp"].tolist())

    for ref_toks, hyp_toks, chunks in zip(out.references, out.hypotheses, out.alignments):
        for ch in chunks:
            if ch.type == "substitute":
                r_span = " ".join(ref_toks[ch.ref_start_idx : ch.ref_end_idx])
                h_span = " ".join(hyp_toks[ch.hyp_start_idx : ch.hyp_end_idx])
                sub_counts[(r_span, h_span)] += 1
            elif ch.type == "delete":
                for w in ref_toks[ch.ref_start_idx : ch.ref_end_idx]:
                    del_counts[w] += 1
            elif ch.type == "insert":
                for w in hyp_toks[ch.hyp_start_idx : ch.hyp_end_idx]:
                    ins_counts[w] += 1

    return {
        "substitutions": pd.DataFrame(
            [(r, h, n) for (r, h), n in sub_counts.most_common(top_k)],
            columns=["reference", "prediction", "frequency"],
        ),
        "deletions": pd.DataFrame(del_counts.most_common(top_k), columns=["deleted_word", "frequency"]),
        "insertions": pd.DataFrame(ins_counts.most_common(top_k), columns=["inserted_word", "frequency"]),
    }


# compare error rate oov, rare words, n common words based on train data
def rare_word_errors(
    per_utt: pd.DataFrame,
    train_manifest: pd.DataFrame,
    rare_max_freq: int = 2,
) -> pd.DataFrame:
    train_vocab: Counter[str] = Counter()
    ref_col = "text_norm" if "text_norm" in train_manifest.columns else "text"
    for line in train_manifest[ref_col].dropna():
        train_vocab.update(text.normalize(str(line)).split())

    valid = per_utt[per_utt["ref"].str.len() > 0]
    out = jiwer.process_words(valid["ref"].tolist(), valid["hyp"].tolist())

    buckets = {
        "OOV (not in train)": [0, 0],
        f"Rare (1-{rare_max_freq} in train)": [0, 0],
        f"Common (>{rare_max_freq} in train)": [0, 0],
    }

    for ref_toks, chunks in zip(out.references, out.alignments):
        err_pos = set()
        for ch in chunks:
            if ch.type in ("substitute", "delete"):
                err_pos.update(range(ch.ref_start_idx, ch.ref_end_idx))

        for idx, tok in enumerate(ref_toks):
            freq = train_vocab[tok]
            key = (
                "OOV (not in train)"
                if freq == 0
                else (f"Rare (1-{rare_max_freq} in train)" if freq <= rare_max_freq else f"Common (>{rare_max_freq} in train)")
            )
            buckets[key][0] += 1
            if idx in err_pos:
                buckets[key][1] += 1

    rows = []
    for label, (tot, err) in buckets.items():
        rows.append(
            {
                "word_category": label,
                "total_test_token": tot,
                "incorrect_token": err,
                "incorrect_proportion": (err / tot) if tot > 0 else float("nan"),
            }
        )
    return pd.DataFrame(rows)


# evaluate segment phenomena
def spoken_phenomena_scores(per_utt: pd.DataFrame) -> pd.DataFrame:
    df = per_utt.copy()
    has_hyphen = df["ref_raw"].str.contains(r"\b\w+-\w+\b", regex=True, na=False)
    has_stutter = df["ref"].str.contains(r"\b(\w+)\s+\1\b", regex=True, na=False)
    is_mixed = df["language"].astype(str).str.contains("Indonesia", case=False, na=False) if "language" in df.columns else pd.Series(False, index=df.index)

    subsets = [
        ("All Test Segments", df),
        ("Reduplication (hyphen)", df[has_hyphen]),
        ("Stutter", df[has_stutter]),
        ("Code-Switching (Jawa-Indonesia)", df[is_mixed]),
        ("No Code-Switching", df[~is_mixed]),
    ]

    rows = []
    for name, sub_df in subsets:
        if sub_df.empty:
            continue
        stats = _corpus_stats(sub_df["ref"].tolist(), sub_df["hyp"].tolist())
        rows.append(
            {
                "phenomena": name,
                "n_utterances": stats["n_utterances"],
                "wer": stats["wer"],
                "cer": stats["cer"],
            }
        )
    return pd.DataFrame(rows)


def plot_error_analysis(
    per_utt: pd.DataFrame,
    train_manifest: pd.DataFrame,
    save_path: Path | None = None,
) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # speaker
    if "speaker_id" in per_utt.columns:
        spk_df = scores_by_df(per_utt, "speaker_id")
        spk_df.set_index("speaker_id")[["wer", "cer"]].plot.bar(ax=axes[0, 0], rot=0, color=["#2b5c8f", "#5fa8d3"])
        axes[0, 0].set(title="WER & CER per Test Speaker", ylabel="Error Score", xlabel="")
        axes[0, 0].grid(axis="y", linestyle="--", alpha=0.4)

    # dialecr
    col2 = "dialek" if ("dialek" in per_utt.columns and per_utt["dialek"].nunique() > 1) else ("language" if "language" in per_utt.columns else None)
    if col2:
        cat_df = scores_by_df(per_utt, col2)
        cat_df.set_index(col2)[["wer", "cer"]].plot.barh(ax=axes[0, 1], color=["#d95f02", "#fc8d62"])
        axes[0, 1].set(title=f"WER & CER per {col2.capitalize()}", xlabel="Error Score", ylabel="")
        axes[0, 1].grid(axis="x", linestyle="--", alpha=0.4)

    # quality/event
    col3 = "quality" if ("quality" in per_utt.columns and per_utt["quality"].nunique() > 1) else ("events" if "events" in per_utt.columns else None)
    if col3:
        q_df = scores_by_df(per_utt, col3)
        q_df.set_index(col3)[["wer", "cer"]].plot.bar(ax=axes[1, 0], rot=0, color=["#1b9e77", "#66c2a5"])
        axes[1, 0].set(title=f"WER & CER per {col3.capitalize()}", ylabel="Error Score", xlabel="")
        axes[1, 0].grid(axis="y", linestyle="--", alpha=0.4)

    # oov n rare words
    rare_df = rare_word_errors(per_utt, train_manifest)
    axes[1, 1].bar(rare_df["word_category"], rare_df["incorrect_proportion"], color="#7570b3")
    axes[1, 1].set(title="Word Error Proportion: OOV vs Common Words", ylabel="Error Proportion(Sub + Del)", xlabel="")
    axes[1, 1].tick_params(axis="x", rotation=12)
    axes[1, 1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def scores_by_df(per_utt: pd.DataFrame, column: str) -> pd.DataFrame:
    rows = []
    for val, grp in per_utt.fillna({column: "unknown"}).groupby(column):
        stats = _corpus_stats(grp["ref"].tolist(), grp["hyp"].tolist())
        rows.append({column: str(val), "wer": stats["wer"], "cer": stats["cer"]})
    return pd.DataFrame(rows).sort_values("wer", ascending=True).reset_index(drop=True)