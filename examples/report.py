"""Render live queries and indexed folders to a standalone, offline HTML report."""
from __future__ import annotations

import argparse
import base64
import io
import os
import re
from contextlib import closing
from html import escape
from pathlib import Path

from PIL import Image, ImageOps

from experiment2.library import connect, fingerprint, search

STYLE = """
*{box-sizing:border-box} body{margin:0;background:#edf2f4;color:#172e36;
font:17px/1.5 'Segoe UI','Microsoft YaHei',sans-serif}
main{width:1000px;max-width:100%;margin:auto}
section{margin:0 auto 28px;padding:32px 42px 34px;background:white;border-top:6px solid #11695f}
header,figcaption,footer,.line{display:flex;align-items:center;justify-content:space-between;gap:16px}
header{color:#14685e;font-size:16px;font-weight:700;letter-spacing:1px}
code,.num{font:16px Consolas,monospace;color:#42616c;letter-spacing:0}
h1{font-size:29px;line-height:1.4;margin:18px 0;color:#102d37}
h2{font-size:20px;margin:0} article{padding:17px 22px;background:#f0f7f5;border-left:4px solid #188978}
p{margin:8px 0 0;font-size:18px;color:#2b484f;line-height:1.45}
.gallery{display:grid;grid-template-columns:1fr 1fr;gap:24px}
figure{margin:0} img{width:100%;height:220px;object-fit:cover;border-radius:5px}
figcaption{padding:5px 0 0;font-size:16px}
footer{border-top:1px solid #d7e2e5;color:#48606c;font-size:15px;margin-top:23px;padding-top:14px}
table{border-collapse:collapse;width:100%;text-align:left}
th,td{border-bottom:1px solid #d7e2e5;padding:12px 16px}
th{background:#eaf5f1;color:#155e56;font-size:15px}
td:first-child{font-weight:600}td:last-child,th:last-child{text-align:right}
@media(max-width:660px){section{padding:20px}.gallery{grid-template-columns:1fr}
.line,header,footer{align-items:start;flex-direction:column;gap:4px}td,th{padding:9px 4px}}
"""


def image_card(hit):
    path = Path(hit["path"])
    with Image.open(path) as image:
        thumb = ImageOps.exif_transpose(image).convert("RGB")
        thumb.thumbnail((900, 700))
        buffer = io.BytesIO()
        thumb.save(buffer, format="JPEG", quality=90)
    data = base64.b64encode(buffer.getvalue()).decode()
    return (f'<figure><img alt="{escape(path.name)}" src="data:image/jpeg;base64,{data}">'
            f'<figcaption><code>{escape(path.name)}</code>'
            f'<b>{hit["score"]:.4f}</b></figcaption></figure>')


def render(db, paper_query, image_query):
    records = []
    for row in db.execute("SELECT * FROM files ORDER BY path"):
        path = Path(row["path"])
        if path.is_file() and fingerprint(path) == (row["size"], row["modified"]):
            records.append((row["kind"], path))
    papers = [path for kind, path in records if kind == "paper"]
    pictures = len(records) - len(papers)
    hits = search(db, "paper", paper_query, 1)
    images = search(db, "image", image_query, 2)
    if not hits or not images:
        raise ValueError("请先导入论文与图片")
    hit = hits[0]
    paper = Path(hit["path"])
    gallery = "".join(image_card(item) for item in images)
    folders = "".join(
        f'<tr><td>{escape(p.parent.name)}/</td><td><code>{escape(p.name)}</code></td>'
        f'<td>{p.stat().st_size / 1048576:.2f} MiB</td></tr>' for p in papers)
    quote = hit["snippet"]
    # In a compact card, keep the matched term and the words that follow it.
    terms = sorted(re.findall(r"[a-zA-Z0-9-]{4,}", paper_query), key=len, reverse=True)
    for term in terms:
        match = re.search(re.escape(term), quote, re.I)
        if match and match.start() > 20:
            quote = "… " + quote[match.start():]
            break
    if len(quote) > 151:
        quote = quote[:151].rsplit(" ", 1)[0] + "…"
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>本地多模态助手 · 检索与归档</title><style>{STYLE}</style>
<main>
<section id="retrieval">
<header><span>01　跨语言论文检索</span><code>search_paper　/　TOP 1</code></header>
<h1>{escape(paper_query)}</h1>
<article>
<div class="line"><h2>{escape(paper.parent.name)}/{escape(paper.name)}</h2>
<strong>第 {hit["page"]} 页　·　{hit["score"]:.4f}</strong></div>
<p>{escape(quote)}</p></article>
<header style="margin-top:30px"><span>02　以文搜图</span><code>search_image　/　TOP 2</code></header>
<h1>{escape(image_query)}</h1>
<div class="gallery">{gallery}</div>
<footer><span>本地索引　{len(papers)} 篇论文　/　{pictures} 张图片</span>
<span>各项分数仅用于同一次查询内排序</span></footer>
</section>
<section id="filing">
<header><span>03　归档后的目录</span><code>add_paper　/　organize_papers</code></header>
<h1>{len(papers)} 篇论文，{len(set(p.parent for p in papers))} 个目录</h1>
<table><thead><tr><th>上级目录</th><th>已索引文件</th><th>文件大小</th></tr></thead>
<tbody>{folders}</tbody></table>
<footer><span>SQLite · 本地文件核验</span><span>只显示路径、大小及修改时间与索引一致的文件</span></footer>
</section></main></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从索引生成本地检索与目录快照")
    parser.add_argument("--db", default=os.getenv("LAB_DB", ".lab/index.sqlite3"))
    parser.add_argument("--paper", default="Transformer 的核心架构是什么？")
    parser.add_argument("--image", default="草地上的斑马")
    parser.add_argument("--out", type=Path, default=Path("runs/report.html"))
    args = parser.parse_args()
    with closing(connect(args.db)) as db:
        html = render(db, args.paper, args.image)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(args.out)
