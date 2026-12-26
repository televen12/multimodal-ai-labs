"""Command line interface for both experiments."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import zipfile
from contextlib import closing
from pathlib import Path


def parser():
    app = argparse.ArgumentParser(description="多模态实验 · 噪声检测与本地资料管理")
    sub = app.add_subparsers(dest="action", required=True)
    sub.add_parser("download_models", help="预下载并校验全部本地模型")
    detect = sub.add_parser("detect_noise", help="识别标注错误的图片")
    detect.add_argument("annotations", type=Path, help="JSON 标注")
    detect.add_argument("images", type=Path, help="ZIP 或解压后的图片目录")
    detect.add_argument("--output", type=Path, default=Path("runs/experiment1"))
    detect.add_argument("--count", type=int, default=50)
    for action, help_text in [
        ("index_papers", "递归导入 PDF 文献"),
        ("index_images", "递归导入图像"),
        ("add_paper", "分析、归档并索引一篇 PDF"),
        ("organize_papers", "一次性整理目录中的 PDF"),
        ("search_paper", "返回相关论文、页码及片段"),
        ("search_image", "用中英文句子检索图片"),
    ]:
        cmd = sub.add_parser(action, help=help_text)
        cmd.add_argument("--db", default=os.environ.get("LAB_DB", ".lab/index.sqlite3"),
                         help="独立索引文件路径")
        cmd.add_argument("--json", action="store_true", help="机器可读的 JSON 输出")
        if action.startswith("search"):
            cmd.add_argument("query")
            cmd.add_argument("-k", "--top-k", type=int, default=5)
            cmd.add_argument("--files-only", action="store_true", help="仅输出文件路径")
        else:
            cmd.add_argument("path", type=Path)
        if action in {"add_paper", "organize_papers"}:
            cmd.add_argument("--topics", required=True, help="用逗号分隔，如 CV,NLP,RL")
            cmd.add_argument("--dest", type=Path, help="归档根目录（默认在原目录内整理）")
            cmd.add_argument("--dry-run", action="store_true", help="预览分类，不移动文件")
    return app


def output(data):
    print(json.dumps(data, ensure_ascii=False, indent=2))


def run(args):
    from lab import encoders
    if args.action == "download_models":
        for name in encoders.FILES:
            print(f"已校验 {encoders.weight(name)}")
        return 0
    if args.action == "detect_noise":
        from experiment1.detect import detect
        detect(args.annotations, args.images, args.output, args.count)
        return 0

    from experiment2 import library
    from experiment2.organize import organize, parse_topics
    kind = "image" if "image" in args.action else "paper"
    with closing(library.connect(args.db)) as db:
        if args.action.startswith("index"):
            stats = library.index(db, args.path, kind)
            if args.json:
                output(stats)
            else:
                print("新增或更新 {indexed} · 未变化 {unchanged} · 失败 {failed} · "
                      "清理失效索引 {removed}".format(**stats))
            return 2 if stats["failed"] else 0

        if args.action.startswith("search"):
            hits = library.search(db, kind, args.query, args.top_k)
            if args.json:
                output([hit["path"] for hit in hits] if args.files_only else hits)
            elif not hits:
                print("没有可用结果，请先建立或更新索引。", file=sys.stderr)
            else:
                for rank, hit in enumerate(hits, 1):
                    if args.files_only:
                        print(hit["path"])
                        continue
                    page = f" · 第 {hit['page']} 页" if kind == "paper" else ""
                    print(f"{rank:02}  {hit['score']:.4f}{page}  {hit['path']}")
                    if kind == "paper":
                        print(f"    {hit['snippet']}")
            return 0

        plans, failed = organize(db, args.path, parse_topics(args.topics), args.dest,
                                 single=args.action == "add_paper", dry_run=args.dry_run)
        if args.json:
            output(dict(items=plans, failed=failed))
        else:
            for plan in plans:
                print(f"{plan['topic']}  {Path(plan['source']).name} → {plan['destination']}")
            print(f"{'预览' if args.dry_run else '已归档'} {len(plans)} · 失败 {failed}")
        return 2 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(run(parser().parse_args()))
    except (OSError, ValueError, KeyError, RuntimeError, sqlite3.Error,
            zipfile.BadZipFile, ImportError) as error:
        print(f"错误：{error}", file=sys.stderr)
        sys.exit(1)
