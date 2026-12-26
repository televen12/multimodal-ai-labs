"""Classify papers by content and file them without overwriting user files."""
from __future__ import annotations

import os
import re
import shutil
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium

from lab import encoders as enc
from . import library as lib

# Descriptions disambiguate short acronyms. Arbitrary user-defined topics work too.
TOPICS = {
    "cv": "computer vision, image recognition, object detection, visual features, segmentation, 计算机视觉",
    "nlp": "natural language processing, machine translation, text, language models, 自然语言处理",
    "rl": "reinforcement learning, policy optimization, reward, actor critic, agent, 强化学习",
    "multimodal": "vision-language, vision and language, image-text, image and text, caption, image-language, natural language supervision, multimodal, 多模态学习",
    "generative": "generative models, image synthesis, diffusion models, generative adversarial networks, 生成模型",
    "robotics": "robotics, robotic manipulation, embodied intelligence, vision-language-action, 具身智能",
}
EXTRA_TERMS = {
    "cv": ["visual representation", "vision foundation model", "image classification",
           "visual backbone", "video understanding"],
    "nlp": ["question answering", "text retrieval", "language understanding"],
    "generative": ["image generation", "image editing", "video generation", "text-to-image"],
    "robotics": ["robotic control", "robot learning", "robot policies", "robot actions",
                 "robot planning", "action planning", "robot manipulation"],
}


def parse_topics(raw):
    names = [name.strip() for name in re.split(r"[,，]", raw)]
    for name in names:
        if (not name or name.startswith(".") or name.endswith(".")
                or re.search(r'[\\/:*?"<>|\x00-\x1f]', name)
                or re.fullmatch(r"(?i)(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?", name)):
            raise ValueError(f"无效的主题文件夹名：{name!r}")
    if len({t.casefold() for t in names}) != len(names):
        raise ValueError("主题不能重复")
    return names


def abstract(path):
    with closing(lib.pdf_pages(path)) as pages:
        first = next(pages, (0, ""))[1]
        if not first:
            raise ValueError("未找到可读取的正文，请先做 OCR")
        # Give the title and the paper's own summary more weight than author metadata.
        fields = re.split(r"\babstract\b|摘\s*要", first, maxsplit=1, flags=re.I)
        if len(fields) == 2:
            return fields[0][:155] + " " + fields[1][:1100]
        return first[:1250]


def classify(summary, topics, topic_vectors):
    scores = topic_vectors @ enc.sentences([summary])[0]
    # Reward explicit technical phrases, particularly when categories are close.
    for i, topic in enumerate(topics):
        terms = TOPICS.get(topic.lower(), topic).lower().split(", ")
        terms.extend(EXTRA_TERMS.get(topic.lower(), []))
        hits = sum(term in summary.lower() for term in terms)
        scores[i] += 0.018 * min(hits, 3)
    return topics[int(np.argmax(scores))], float(scores.max())


def destination(root, topic, name, reserved):
    folder = root / topic
    if folder.is_symlink() or folder.resolve().parent != root:
        raise ValueError(f"拒绝写入链接或越界目录：{folder}")
    candidate = folder / name
    original = candidate
    n = 1
    while candidate in reserved or os.path.lexists(candidate):
        candidate = folder / f"{original.stem} ({n}){original.suffix}"
        n += 1
    reserved.add(candidate)
    return candidate


def file_paper(db, path, dest, stamp):
    """Commit a verified copy and a fresh index before retiring the source."""
    cached = lib.current(db, path, "paper")
    rows = None if cached else lib.paper_rows(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.parent.is_symlink() or dest.parent.resolve() != dest.parent:
        raise ValueError(f"目标目录已改变：{dest.parent}")
    if lib.fingerprint(path) != stamp:
        raise OSError("分析时源文件发生变化，请重试")
    # 'xb' reserves the name atomically, including when another process races us.
    with dest.open("xb") as out:
        with path.open("rb") as src:
            shutil.copyfileobj(src, out)
    shutil.copystat(path, dest)
    if (lib.fingerprint(path) != stamp or enc.checksum(dest) != enc.checksum(path)):
        raise OSError("文件校验失败，保留原文件以便检查")
    with db:
        db.execute("DELETE FROM files WHERE path=?", (str(dest),))
        if cached:
            db.execute("UPDATE files SET path=?,size=?,modified=? WHERE id=?",
                       (str(dest), *lib.fingerprint(dest), cached["id"]))
        else:
            lib.store(db, dest, "paper", lib.fingerprint(dest), rows)
            db.execute("DELETE FROM files WHERE path=?", (str(path),))
    if lib.fingerprint(path) != stamp:
        raise OSError("复制后源文件已变化，同时保留两份文件")
    path.unlink()


def organize(db, source, topics, dest=None, *, single=False, dry_run=False):
    source = Path(source).expanduser()
    if source.is_symlink():
        raise ValueError("不处理符号链接")
    source = source.resolve()
    if single:
        if not source.is_file() or source.suffix.lower() != ".pdf":
            raise ValueError(f"需要 PDF 文件：{source}")
        paths = [source]
    else:
        paths = list(lib.scan(source, "paper"))
    root = Path(dest).expanduser().resolve() if dest else (source.parent if single else source)
    if single and not dest and source.parent.name in topics:
        root = source.parent.parent
    folders = {root / t for t in topics}
    plans, reserved, failed = [], set(), 0
    vectors = None
    for path in paths:
        if path.parent in folders:
            continue
        try:
            stamp = lib.fingerprint(path)
            text = abstract(path)
            if vectors is None:
                vectors = enc.sentences([TOPICS.get(t.lower(), t) for t in topics], query=True)
            label, score = classify(text, topics, vectors)
            target = destination(root, label, path.name, reserved)
            if not dry_run:
                file_paper(db, path, target, stamp)
            plans.append(dict(source=str(path), destination=str(target), topic=label,
                              score=round(score, 5), moved=not dry_run))
        except (OSError, ValueError, pdfium.PdfiumError) as exc:
            failed += 1
            print(f"跳过 {path.name} · {exc}", file=sys.stderr)
    return plans, failed
