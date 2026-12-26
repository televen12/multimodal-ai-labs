"""Local ONNX inference. Model downloads never include user queries or documents."""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from tokenizers import Tokenizer

VISION = "onnx-community/siglip2-base-patch16-224-ONNX"
TEXT = "Xenova/multilingual-e5-small"
REVISIONS = {
    VISION: "dedd1e35000301332db9d8d769b3c0f9d5af72ad",
    TEXT: "761b726dd34fb83930e26aab4e9ac3899aa1fa78",
}
FILES = {
    "vision/tokenizer.json": "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
    "vision/text_model_quantized.onnx": "3a0603d3a00c05a80a6ded4743c16aaac7b1e62cdcc7e362e7ce418659b96400",
    "vision/vision_model.onnx": "c0573e3f4140c3a7c4e9cc5912bd6b26a033b46a6a8e8af26cbea262b163bcad",
    "text/tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    "text/model_quantized.onnx": "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
}


def checksum(file: Path) -> str:
    digest = hashlib.sha256()
    with file.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


@lru_cache(maxsize=None)
def weight(name: str) -> Path:
    root = Path(os.getenv("LAB_MODELS", ".lab/models")).expanduser()
    path = root / name
    if path.is_file() and checksum(path) == FILES[name]:
        return path
    if os.getenv("LAB_OFFLINE") == "1":
        raise RuntimeError(f"离线模式下模型缺失或校验失败：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    repo = VISION if name.startswith("vision/") else TEXT
    remote = ("onnx/" if name.endswith(".onnx") else "") + path.name
    host = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    print(f"下载 {repo}/{remote} …", file=sys.stderr)
    # Some mirrors only serve 'main'. Both sources must match the same pinned SHA-256.
    for ref in (REVISIONS[repo], "main"):
        url = f"{host}/{repo}/resolve/{ref}/{remote}"
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            part = Path(tmp.name)
        try:
            with urllib.request.urlopen(url, timeout=90) as response, part.open("wb") as output:
                shutil.copyfileobj(response, output, 1024 * 1024)
            if checksum(part) != FILES[name]:
                raise ValueError(f"SHA-256 校验失败：{name}")
            part.replace(path)
            return path
        except (OSError, ValueError) as exc:
            if ref == "main":
                raise RuntimeError(f"请检查 HF_ENDPOINT 或模型缓存。{name} 下载失败：{exc}") from exc
        finally:
            part.unlink(missing_ok=True)


def unit(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


@lru_cache(maxsize=None)
def session(name: str) -> ort.InferenceSession:
    config = ort.SessionOptions()
    config.intra_op_num_threads = int(os.getenv("LAB_THREADS", min(6, os.cpu_count() or 1)))
    config.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(weight(name)), config, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=None)
def tokenizer(kind: str) -> Tokenizer:
    tok = Tokenizer.from_file(str(weight(f"{kind}/tokenizer.json")))
    if kind == "vision":
        tok.enable_truncation(max_length=64)
        tok.enable_padding(length=64, pad_id=0, pad_token="<pad>")
    else:
        tok.enable_truncation(max_length=512)
        tok.enable_padding(pad_id=1, pad_token="<pad>")
    return tok


def pixels(image: Image.Image) -> np.ndarray:
    image = ImageOps.exif_transpose(image).convert("RGB")
    resized = image.resize((224, 224), Image.Resampling.BILINEAR)
    return (np.asarray(resized, dtype=np.float32) / 127.5 - 1).transpose(2, 0, 1)


def image_vectors(batch: list[np.ndarray]) -> np.ndarray:
    model = session("vision/vision_model.onnx")
    values = np.ascontiguousarray(batch, dtype=np.float32)
    return unit(model.run(["pooler_output"], {"pixel_values": values})[0])


def captions(texts: list[str]) -> np.ndarray:
    model = session("vision/text_model_quantized.onnx")
    tok = tokenizer("vision")
    result = []
    for i in range(0, len(texts), 16):
        encoded = tok.encode_batch([t.lower().strip() for t in texts[i:i + 16]])
        ids = np.asarray([e.ids for e in encoded], dtype=np.int64)
        result.append(model.run(["pooler_output"], {"input_ids": ids})[0])
    return unit(np.vstack(result))


def sentences(texts: list[str], *, query: bool = False) -> np.ndarray:
    """Multilingual E5 with attention-masked mean pooling."""
    model = session("text/model_quantized.onnx")
    tok = tokenizer("text")
    prefix = "query: " if query else "passage: "
    result = []
    for i in range(0, len(texts), 8):
        encoded = tok.encode_batch([prefix + t.strip() for t in texts[i:i + 8]])
        ids = np.asarray([e.ids for e in encoded], dtype=np.int64)
        mask = np.asarray([e.attention_mask for e in encoded], dtype=np.int64)
        inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden = model.run(["last_hidden_state"], inputs)[0]
        weights = mask[..., None].astype(np.float32)
        result.append((hidden * weights).sum(axis=1) / weights.sum(axis=1))
    return unit(np.vstack(result))
