"""Blind ranking from pixels, label text, and leave-one-out visual evidence."""
from __future__ import annotations

import csv
import io
import json
import sys
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

from lab.encoders import captions, image_vectors, pixels, unit


def read_annotations(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    items = [(r.get("filename") or r.get("image_name"),
              r.get("annotation_cls") or r.get("label")) for r in rows]
    if not items or not all(n and label and Path(n).name == n for n, label in items):
        raise ValueError("标注中缺少文件名或标签，或文件名包含目录")
    if len(dict(items)) != len(items):
        raise ValueError("标注中存在重复文件名")
    return items


@contextmanager
def reader(source: Path):
    """Only read the requested members. No zip extraction or resource forks."""
    if source.is_dir():
        yield lambda name: (source / name).read_bytes()
    else:
        with zipfile.ZipFile(source) as archive:
            members = {Path(n).name: n for n in archive.namelist()
                       if "__MACOSX" not in n and not Path(n).name.startswith("._")}
            yield lambda name: archive.read(members[name])


def encode(items, source):
    vectors = []
    with reader(source) as read:
        for start in range(0, len(items), 8):
            batch = []
            for name, _ in items[start:start + 8]:
                with Image.open(io.BytesIO(read(name))) as image:
                    batch.append(pixels(image))
            vectors.append(image_vectors(batch))
            if start % 80 == 0:
                print(f"图像编码 {start + len(batch)}/{len(items)}", file=sys.stderr)
    return np.vstack(vectors)


def label_vectors(labels):
    prompts = []
    for label in labels:
        short = label.split(",")[0]
        prompts.extend([f"a photo of a {short}.", f"this is a photo of {label}.",
                        f"a close-up photograph of the {short}."])
    return unit(captions(prompts).reshape(len(labels), 3, -1).mean(axis=1))


def score(images, texts, given):
    """Combine the text score with leave-one-out agreement of visual neighbors."""
    similarities = images @ texts.T
    visual = images @ images.T
    np.fill_diagonal(visual, -np.inf)
    # Evidence for a candidate label is its strongest OTHER image.
    support = np.column_stack([visual[:, given == c].max(axis=1)
                               for c in range(texts.shape[0])])
    # A singleton has no peer. Use the row median as neutral evidence.
    fallback = np.nanmedian(np.where(np.isfinite(support), support, np.nan), axis=1)
    support = np.where(np.isfinite(support), support, fallback[:, None])
    combined = similarities + 0.30 * support
    original = combined[np.arange(len(given)), given]
    alternatives = combined.copy()
    alternatives[np.arange(len(given)), given] = -np.inf
    best = alternatives.argmax(axis=1)
    gap = alternatives.max(axis=1) - original
    return similarities, combined, best, gap


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def detect(annotations, images, output, count=50):
    items = read_annotations(annotations)
    labels = sorted({label for _, label in items})
    if not (0 < count <= len(items)) or len(labels) < 2:
        raise ValueError("请检查候选数量或类别数量")
    given = np.array([labels.index(label) for _, label in items])
    ims = encode(items, Path(images))
    texts = label_vectors(labels)
    sim, combined, best, gap = score(ims, texts, given)
    ranking = []
    for rank, i in enumerate(np.argsort(-gap, kind="stable"), 1):
        name, original = items[i]
        ranking.append(dict(rank=rank, filename=name, annotation_cls=original,
                            proposed_cls=labels[best[i]], margin=f"{gap[i]:.6f}",
                            text_original=f"{sim[i, given[i]]:.6f}",
                            text_proposed=f"{sim[i, best[i]]:.6f}"))
    target = Path(output)
    target.mkdir(parents=True, exist_ok=True)
    write_csv(target / "ranking.csv", ranking)
    corrections = {r["filename"]: r["proposed_cls"] for r in ranking[:count]}
    results = [dict(filename=name, true_label=corrections[name])
               for name in sorted(corrections)]
    write_csv(target / "noisy_labels.csv", results)
    print(f"{len(items)} 张图片 · {len(labels)} 个类别 · {len(results)} 条修正")
    print(target / "noisy_labels.csv")
