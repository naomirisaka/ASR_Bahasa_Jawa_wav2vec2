from __future__ import annotations
import numpy as np
import pandas as pd
import torch
import audio, data
from structs import TARGET_SR, Paths, Prediction

MIN_SAMPLES = 400

def _device(device: str | torch.device | None = None) -> torch.device:
    return torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_trained(model_dir, device: str | torch.device | None = None):
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    processor = Wav2Vec2Processor.from_pretrained(model_dir)
    model = Wav2Vec2ForCTC.from_pretrained(model_dir).to(_device(device)).eval()
    return model, processor

def _to_float32(wav: np.ndarray) -> np.ndarray:
    wav = np.asarray(wav)
    if np.issubdtype(wav.dtype, np.integer):
        wav = wav / float(np.iinfo(wav.dtype).max)
    return wav.astype(np.float32)

def _log_probs(wavs: list[np.ndarray], model, processor) -> list[np.ndarray]:
    """Log-probabilitas token per frame (frame x vocab) tiap audio, tanpa frame padding."""
    wavs = [np.pad(w, (0, max(0, MIN_SAMPLES - len(w)))) for w in wavs]
    inputs = processor(wavs, sampling_rate=TARGET_SR, return_tensors="pt", padding=True)
    dev = next(model.parameters()).device
    kwargs = {"attention_mask": inputs["attention_mask"].to(dev)} if "attention_mask" in inputs else {}
    with torch.inference_mode():
        logits = model(inputs["input_values"].to(dev), **kwargs).logits
    n_frames = model._get_feat_extract_output_lengths(torch.tensor([len(w) for w in wavs])).tolist()
    lp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
    return [lp[i, :n] for i, n in enumerate(n_frames)]

def _decode(wavs: list[np.ndarray], model, processor, decoder=None) -> list[str]:
    """Greedy CTC (argmax per frame), atau beam search ``decoder`` dari ``lm.build_decoder`` bila diberikan."""
    lps = _log_probs(wavs, model, processor)
    if decoder is not None:
        return [decoder.decode(lp).strip() for lp in lps]
    return [t.strip() for t in processor.batch_decode([lp.argmax(-1).tolist() for lp in lps])]

def transcribe(wav: np.ndarray, sr: int, model, processor, decoder=None) -> str:
    wav = audio.to_mono(_to_float32(wav))
    if wav.size == 0:
        return ""
    wav = audio.resample(wav, int(sr), TARGET_SR)
    return _decode([wav], model, processor, decoder)[0]

def predict_log_probs(df: pd.DataFrame, paths: Paths, model, processor, batch_size: int = 8) -> list[np.ndarray]:
    """Log-probabilitas tiap segmen manifest (urutan sama). Dihitung sekali, lalu dipakai ulang untuk mencoba banyak
    bobot LM (``lm.tune``) tanpa menjalankan model lagi."""
    utts = list(data.iter_utterances(df))
    out: list[np.ndarray] = []
    for i in range(0, len(utts), batch_size):
        out += _log_probs([audio.load_segment(u, paths) for u in utts[i:i + batch_size]], model, processor)
    return out

def predict_manifest(df: pd.DataFrame, paths: Paths, model, processor, batch_size: int = 8,
                     decoder=None) -> list[Prediction]:
    utts = list(data.iter_utterances(df))
    preds: list[Prediction] = []
    for i in range(0, len(utts), batch_size):
        chunk = utts[i:i + batch_size]
        wavs = [audio.load_segment(u, paths) for u in chunk]
        preds += [Prediction(utt_id=u.utt_id, reference=u.text, hypothesis=h)
                  for u, h in zip(chunk, _decode(wavs, model, processor, decoder))]
    return preds