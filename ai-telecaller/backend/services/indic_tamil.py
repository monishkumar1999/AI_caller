"""Local AI4Bharat Tamil IndicConformer. Run as a module to install model data."""
import hashlib
import os
from functools import lru_cache
from pathlib import Path

import numpy as np


REPO = "csndhanasekar/sherpa-onnx-indicconformer-ta-int8"
REVISION = "a41ba03ed8e489eda5e108cb49099b7c9cf83e8b"
FILES = {
    "model.int8.onnx": "dfedd42ca1a143fa0f08808b6b5d8f03d1a86e904d68375b335e39417128c0de",
    "tokens.txt": "61c6ad5e1d4b28ebbd38853209cf169bdc4dcd62cc32d9ec5185f3530371636d",
    "LICENSE": "1c6a777dde0576732ae572cdf23f327c86dff916f6ab0197fa04b5e2add59731",
}


def model_dir() -> Path:
    return Path(os.getenv("INDIC_TAMIL_DIR", str(Path(__file__).resolve().parents[2] / "models/indic-ta")))


def verify(path: Path, expected: str):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected checksum for {path.name}")


def install():
    """Explicit pinned download. No code or model fetches during calls."""
    import httpx

    folder = model_dir()
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = folder / name
        if not path.exists():
            tmp = path.with_suffix(path.suffix + ".part")
            url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
            with httpx.stream("GET", url, follow_redirects=True, timeout=90) as response:
                response.raise_for_status()
                with tmp.open("wb") as output:
                    for chunk in response.iter_bytes():
                        output.write(chunk)
            verify(tmp, digest)
            tmp.replace(path)
        verify(path, digest)
    print(f"Verified Tamil speech model in {folder}")


@lru_cache(maxsize=1)
def load():
    import onnxruntime as ort

    folder = model_dir()
    for name in ("model.int8.onnx", "tokens.txt"):
        verify(folder / name, FILES[name])
    tokens = {}
    for line in (folder / "tokens.txt").read_text(encoding="utf-8").splitlines():
        token, index = line.rsplit(" ", 1)
        tokens[int(index)] = token
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(folder / "model.int8.onnx"), options, providers=["CPUExecutionProvider"])
    return session, tokens


@lru_cache(maxsize=1)
def _filters():
    # Reuse the installed Slaney filter bank utility without loading Whisper.
    from faster_whisper.feature_extractor import FeatureExtractor
    return FeatureExtractor.get_mel_filters(16000, 512, 80).astype(np.float32)


def _features(samples: np.ndarray) -> np.ndarray:
    """NeMo 80-band log-mel features, 25 ms frames every 10 ms."""
    emphasized = np.concatenate([samples[:1], samples[1:] - 0.97 * samples[:-1]])
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(emphasized, 200), 400)[::160]
    spectrum = np.fft.rfft(frames * np.hanning(400).astype(np.float32), n=512)
    power = np.square(np.abs(spectrum)).astype(np.float32)
    mel = np.log(_filters() @ power.T + 2.0 ** -24)
    return (mel - mel.mean(axis=1, keepdims=True)) / (mel.std(axis=1, ddof=1, keepdims=True) + 1e-5)


def decode(log_probs: np.ndarray, tokens: dict[int, str]) -> str:
    """Collapse CTC runs before removing blank frames."""
    ids = log_probs.argmax(axis=1)
    starts = np.flatnonzero((ids != 256) & (np.diff(ids, prepend=-1) != 0))
    if not starts.size or np.any(ids[starts] == 0):
        return ""
    scores = log_probs[starts, ids[starts]]
    if not np.isfinite(scores).all() or scores.mean() < -0.85:
        return ""
    return "".join(tokens[int(ids[i])] for i in starts).replace("▁", " ").strip()


def transcribe(samples: np.ndarray) -> str:
    """Recognize mono 16 kHz float32 samples."""
    if len(samples) < 1600 or not np.any(samples):
        return ""
    session, tokens = load()
    mel = _features(samples)
    log_probs = session.run(None, {"audio_signal": mel[None], "length": np.array([mel.shape[1]], dtype=np.int64)})[0]
    return decode(log_probs[0], tokens)


if __name__ == "__main__":
    install()
