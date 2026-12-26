"""Fetch only the requested public sample data. No imports from the assistant."""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

COCO = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
COCO_HASH = "61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e"
PAPERS = Path(__file__).with_name("papers.txt").read_text().split()
SAMPLE = ["1512.03385", "1706.03762", "1707.06347", "2103.00020", "2006.11239", "2406.09246"]


def fetch(url, path):
    with urllib.request.urlopen(url, timeout=90) as stream, path.open("wb") as out:
        shutil.copyfileobj(stream, out, 1024 * 1024)
        length = stream.headers.get("Content-Length")
        if length and int(length) != out.tell():
            raise ValueError("文件未下载完整")


def images(root):
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        archive = Path(tmp) / "coco128.zip"
        fetch(COCO, archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != COCO_HASH:
            raise ValueError("COCO128 文件校验失败")
        with zipfile.ZipFile(archive) as source:
            names = [n for n in source.namelist()
                     if re.fullmatch(r"coco128/images/train2017/\d{12}\.jpg", n)]
            if len(names) != 128:
                raise ValueError("图片数量与预期不符")
            for name in names:
                path = root / Path(name).name
                if not path.exists():
                    with path.open("xb") as out:
                        out.write(source.read(name))
    print(f"COCO128 → {root}")


def papers(ids, root):
    root.mkdir(parents=True, exist_ok=True)
    failed = []
    for pid in ids:
        if not re.fullmatch(r"\d{4}\.\d{4,5}", pid):
            raise ValueError(f"非法 arXiv 编号：{pid}")
        path = root / f"{pid}.pdf"
        if path.exists():
            continue
        try:
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                part = Path(tmp) / path.name
                fetch(f"https://arxiv.org/pdf/{pid}", part)
                with part.open("rb") as fp:
                    if fp.read(4) != b"%PDF":
                        raise ValueError("响应不是 PDF")
                if not path.exists():
                    part.rename(path)
                print(path)
        except (OSError, ValueError) as exc:
            failed.append(pid)
            print(f"{pid} 下载失败 · {exc}", file=sys.stderr)
        time.sleep(3.2)
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="按需准备课程附录中的测试数据")
    parser.add_argument("--papers", choices=["sample", "all"])
    parser.add_argument("--images", action="store_true")
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args()
    if not (args.papers or args.images):
        parser.error("请指定 --images 或 --papers sample/all")
    if args.images:
        images(args.root / "images")
    if args.papers:
        errors = papers(SAMPLE if args.papers == "sample" else PAPERS, args.root / "papers")
        if errors:
            sys.exit(f"可重试下载：{', '.join(errors)}")
