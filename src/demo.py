from __future__ import annotations
import argparse
import inspect
import itertools
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import soundfile as sf
import gradio as gr
import infer

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "results" / "runs" / "xlsr300m_e60" / "best"
MIC_SR = 16000
MIN_REC_S = 0.3
QUIET_PEAK = 0.01

MENU = """
-------------------------------------
| Demo ASR Bahasa Jawa (Kelompok 7) |
-------------------------------------

Pilih mode demo:
  1) Live demo dengan mikrofon
  2) Input path file audio
  q) Keluar
"""

class Spinner:
    FRAMES = "|/-\\"

    def __init__(self, text: str):
        self.text = text
        self._stop = threading.Event()
        self._thread = None
        self._t0 = 0.0
        self._tty = bool(getattr(sys.stdout, "isatty", lambda: False)())

    def _line(self, frame: str) -> str:
        secs = f"{time.time() - self._t0:.1f}".replace(".", ",")
        return f"\r{frame} {self.text}... {secs} s "

    def _spin(self) -> None:
        for frame in itertools.cycle(self.FRAMES):
            if self._stop.is_set():
                return
            sys.stdout.write(self._line(frame))
            sys.stdout.flush()
            time.sleep(0.12)

    def __enter__(self):
        self._t0 = time.time()
        if self._tty:
            self._thread = threading.Thread(target=self._spin, daemon=True)
            self._thread.start()
        else:
            print(f"{self.text}...")
        return self

    def __exit__(self, *exc):
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            secs = f"{time.time() - self._t0:.1f}".replace(".", ",")
            sys.stdout.write(f"\r[selesai] {self.text} ({secs} s)".ljust(60) + "\n")
            sys.stdout.flush()
        return False

def load_model(model_dir):
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"Folder model tidak ditemukan: {model_dir}\n"
            "Pastikan folder model sudah diunduh ke sana (config.json, model.safetensors, vocab.json, dan lainnya)."
        )
    with Spinner("Memuat model"):
        model, processor = infer.load_trained(model_dir)
        infer.transcribe(np.zeros(MIC_SR, dtype="float32"), MIC_SR, model, processor)  # pemanasan
    return model, processor

def record_mic(sr: int = MIC_SR) -> np.ndarray:
    import sounddevice as sd

    chunks = []

    def on_audio(indata, frames, time_info, status):
        chunks.append(indata.copy())

    with sd.InputStream(samplerate=sr, channels=1, dtype="float32", callback=on_audio):
        input(">> Merekam... bicara sekarang, tekan Enter untuk berhenti. ")
    return np.concatenate(chunks)[:, 0] if chunks else np.zeros(0, dtype="float32")

def _show(wav, sr, model, processor) -> None:
    with Spinner("Memproses audio"):
        text = infer.transcribe(wav, sr, model, processor)
    print("Transkripsi:", text if text else "(kosong, tidak ada ucapan terdeteksi)")

def mic_mode(model, processor) -> None:
    while True:
        cmd = input("Enter = mulai rekam, q = kembali: ").strip().lower()
        if cmd == "q":
            return
        try:
            wav = record_mic()
        except ImportError:
            print("Paket 'sounddevice' belum terpasang. Jalankan: pip install sounddevice")
            return
        except Exception as e:
            print(f"Mikrofon tidak bisa dipakai ({type(e).__name__}: {e})")
            return
        if len(wav) < MIC_SR * MIN_REC_S:
            print("Rekaman terlalu pendek, coba lagi.")
            continue
        if float(np.abs(wav).max()) < QUIET_PEAK:
            print("Peringatan: suara hampir tidak terdengar. Cek mikrofon yang dipilih di pengaturan sistem.")
        _show(wav, MIC_SR, model, processor)

def file_mode(model, processor) -> None:
    """Tanya path file berulang kali; baris kosong atau ``q`` kembali ke menu."""
    while True:
        raw = input("Path file audio (kosong atau q = kembali): ").strip().strip('"').strip("'")
        if raw.lower() in ("", "q"):
            return
        path = Path(raw).expanduser()
        if not path.is_file():
            print(f"File tidak ditemukan: {path}")
            continue
        try:
            wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
        except Exception as e:
            print(f"Gagal membaca audio ({type(e).__name__}: {e})")
            continue
        _show(wav, sr, model, processor)

def interactive(model, processor) -> None:
    while True:
        print(MENU)
        choice = input("Pilihan: ").strip().lower()
        if choice == "1":
            mic_mode(model, processor)
        elif choice == "2":
            file_mode(model, processor)
        elif choice in ("q", ""):
            return
        else:
            print("Pilihan tidak dikenal. Ketik 1, 2, atau q.")

def launch_web(model, processor) -> None:
    MIC, FILE = "mic", "file"
    EMPTY_HINT = "Transkripsi akan muncul di sini setelah Submit."
    css = "#audio_mic, #audio_up { min-height: 320px; } #audio_mic audio, #audio_up audio { width: 100%; }"

    def run(source, mic_audio, file_audio):
        audio_in = mic_audio if source == MIC else file_audio
        if audio_in is None:
            return "Belum ada audio. Rekam suara atau unggah file dulu, lalu tekan Submit."
        sr, wav = audio_in
        text = infer.transcribe(wav, sr, model, processor)
        return text if text else "(Tidak ada ucapan yang terdeteksi.)"

    blocks_kw = {"css": css} if "css" in inspect.signature(gr.Blocks.__init__).parameters else {}
    with gr.Blocks(title="ASR Bahasa Jawa", **blocks_kw) as app:
        gr.Markdown("# ASR Bahasa Jawa (wav2vec 2.0) - Kelompok 7")
        source = gr.State(MIC)
        with gr.Row():
            with gr.Column():
                with gr.Tabs():
                    with gr.Tab("Mikrofon") as tab_mic:
                        mic = gr.Audio(sources=["microphone"], type="numpy", label="Rekam suara", elem_id="audio_mic")
                    with gr.Tab("Unggah file") as tab_file:
                        up = gr.Audio(sources=["upload"], type="numpy", label="Unggah file audio", elem_id="audio_up")
                with gr.Row():
                    clear = gr.Button("Clear")
                    submit = gr.Button("Submit", variant="primary")
            out = gr.Textbox(label="Transkripsi", lines=6, placeholder=EMPTY_HINT, interactive=False)
        tab_mic.select(lambda: MIC, None, source)
        tab_file.select(lambda: FILE, None, source)
        submit.click(run, [source, mic, up], out)
        clear.click(lambda: (None, None, ""), None, [mic, up, out])

    params = inspect.signature(app.launch).parameters
    kwargs = {}
    if "footer_links" in params:
        kwargs["footer_links"] = []
    if "css" in params:
        kwargs["css"] = css
    app.launch(**kwargs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="folder model terlatih (default: results/runs/xlsr300m_e60/best)")
    ap.add_argument("--web", action="store_true", help="antarmuka web Gradio, bukan terminal")
    args = ap.parse_args()

    try:
        model, processor = load_model(args.model)
    except FileNotFoundError as e:
        sys.exit(str(e))

    if args.web:
        launch_web(model, processor)
    else:
        interactive(model, processor)

if __name__ == "__main__":
    main()