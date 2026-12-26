# 多模态 AI 实验 · 从噪声检测到本地检索

同一套图文编码器可以回答两个问题。给定一张图，它和原有的类别描述是否一致？给定一句描述，图库里哪张照片最符合？本仓库把这两个问题分别用于标注纠错和以文搜图，并为 PDF 文献实现跨语言检索与主题归档。

| 作业 | 交付内容 | 入口 |
|---|---|---|
| 一 · 噪声标签检测 | 441 张图片、97 个类别中选出 50 张，给出修正类别 | **[50 条修正结果](experiment1/results/noisy_labels.csv)** · [全量排序](experiment1/results/ranking.csv) · [实验报告](experiment1/README.md) |
| 二 · 本地文献与图像助手 | PDF 语义检索、页码与片段、仅列文件、单篇及批量归档、以文搜图 | **[评测入口 main.py](main.py)** · [代码](experiment2/) · [运行截图](#运行截图) |

## 运行截图

以下截图来自本地程序读取 SQLite 索引后生成的报告。演示使用课程附录中六个方向各一篇论文和 COCO128 的全部 128 张图片。图片入库只读取像素，不使用类别标注。

![中文检索命中 Transformer 论文第 2 页，草地上的斑马命中两张照片](docs/retrieval.jpg)

先用 `add_paper` 归档一篇，再用 `organize_papers` 整理其余五篇。下图展示了实际目录与索引共同确认的六个文件。再次执行批量整理时移动 0 篇，重新建库时跳过未变化的 6 篇论文和 128 张图片。

![六个主题文件夹以及归档后的文件和大小](docs/filing.jpg)

另一次实验将附录的 **50 篇 PDF** 放在独立目录中执行分类预览。全部文件均能读出正文并得到分类建议，未移动原件。[逐篇分类结果](docs/topic-preview.csv) 保留了文件名、预测主题、排序分数和原文链接。跨学科论文可能有多种归类方式，表中的主题是模型预测。

| 主题 | CV | NLP | RL | Multimodal | Generative | Robotics |
|---|---:|---:|---:|---:|---:|---:|
| 预览篇数 | 11 | 9 | 5 | 11 | 10 | 4 |

## 安装

推荐 64 位 Python 3.12 和 8 GB 以上内存。推理默认使用 CPU，无需 CUDA、API 密钥或单独的数据库服务。下面的命令均在仓库根目录执行。

```bash
git clone https://github.com/televen12/multimodal-ai-labs.git
cd multimodal-ai-labs
python -m venv .venv
```

Windows PowerShell 运行 `.\.venv\Scripts\Activate.ps1`，macOS 或 Linux 运行 `source .venv/bin/activate`。然后安装依赖。

```bash
python -m pip install -r requirements.txt
python main.py --help
python main.py download_models
```

`download_models` 会预取并逐一校验约 825 MB 的模型与分词器。也可以跳过这一步，首次使用时只下载对应功能所需的文件。默认从 Hugging Face 下载，文件保存在 `.lab/models/`。下载中断后可重跑同一命令，校验通过的文件会复用。

<details>
<summary>调整下载源、离线运行和切换数据库</summary>

如果网络无法连接默认模型站点，可自行指定可信的兼容镜像。程序会校验固定的 SHA-256 摘要。以下为 PowerShell 示例。

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
python main.py download_models
$env:LAB_OFFLINE = "1"
```

macOS 或 Linux 可使用 `export HF_ENDPOINT=https://hf-mirror.com` 和 `export LAB_OFFLINE=1`。开启离线模式前需备齐模型。若模型缺失或损坏，程序会报错。样本下载脚本仍需联网。

| 配置 | 默认值 | 用途 |
|---|---|---|
| `LAB_MODELS` | `.lab/models` | 指向已有权重目录 |
| `LAB_DB` | `.lab/index.sqlite3` | 指定数据库，也可在作业二的命令末尾加 `--db 路径` |
| `LAB_THREADS` | 最多 6 个 CPU 线程 | 控制 ONNX Runtime 并行度 |

</details>

## 作业一

直接查看 [noisy_labels.csv](experiment1/results/noisy_labels.csv) 即可获得提交结果。第一列为原始文件名，第二列为完整纠正类别，同义词保留在同一个 CSV 字段中。

复现时，将课程发放的标注 JSON 和 ZIP 放在 `data/Experiment1/` 下。可以直接读取 ZIP，也可把第二个路径换成解压后的图片目录。

```bash
python main.py detect_noise data/Experiment1/experiment_1_infos.json data/Experiment1/Experiment1_Image.zip --count 50 --output runs/experiment1
```

程序以 SigLIP 2 比较图像与 97 类文本，并参考同类其他图片的相似度。它计算最佳替代类别相对原标注的得分差，按差值排序。`runs/experiment1/` 中会生成 `ranking.csv` 和 `noisy_labels.csv`。参数比较、分界处的分数和复核方法见 [作业一实验报告](experiment1/README.md)。

## 作业二

### 1. 准备测试集

已有本地资料时，直接把后续命令中的目录换成自己的目录。下面的可选脚本会下载六篇样本论文和 COCO128，适合在空目录复现实验。

```bash
python examples/download.py --papers sample --images
```

- 六篇样本分别为 [ResNet](https://arxiv.org/abs/1512.03385)、[Transformer](https://arxiv.org/abs/1706.03762)、[PPO](https://arxiv.org/abs/1707.06347)、[CLIP](https://arxiv.org/abs/2103.00020)、[DDPM](https://arxiv.org/abs/2006.11239) 和 [OpenVLA](https://arxiv.org/abs/2406.09246)。
- 要导入附录中的全部论文，可在整理前运行 `python examples/download.py --papers all`。脚本按 [50 个 arXiv 编号](examples/papers.txt) 逐一请求，跳过已存在的同名文件。个别下载失败时可重试。
- [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) 只提取 `images/train2017/` 中的 JPEG 到 `data/images/`。演示图中的图像编号为 34 和 154。

### 2. 建库与检索

```bash
python main.py index_papers data/papers
python main.py index_images data/images
python main.py search_paper "Transformer 的核心架构是什么？" --top-k 3
python main.py search_paper "How do residual connections help train deeper networks?" --files-only
python main.py search_image "草地上的斑马" --top-k 2
python main.py search_image "a person riding a skateboard" --json
```

索引会递归扫描子目录。PDF 按页切成带重叠的片段，每篇论文返回得分最高的一个片段、PDF 页码和文件路径。页码从 1 开始。`--files-only` 仅输出路径，`--json` 可用于脚本评测，`-k` 与 `--top-k` 等价。分数用于同一次查询内排序，没有概率含义。

| 六篇样本库中的实测查询 | 第一条结果 | PDF 页码 |
|---|---|---:|
| Transformer 的核心架构是什么？ | `1706.03762.pdf` | 2 |
| How do residual connections help train deeper networks? | `1512.03385.pdf` | 2 |
| 通过奖励来优化策略的强化学习算法 | `1707.06347.pdf` | 1 |

### 3. 单篇及批量归档

**后两条命令会实际移动文件。** 建议先在样本目录中运行，使用自己的资料前先检查 `--dry-run` 输出。主题由调用者指定，可以使用中英文名称。

```bash
python main.py organize_papers data/papers --topics "CV,NLP,RL,Multimodal,Generative,Robotics" --dry-run
python main.py add_paper data/papers/1706.03762.pdf --topics "CV,NLP,RL,Multimodal,Generative,Robotics"
python main.py organize_papers data/papers --topics "CV,NLP,RL,Multimodal,Generative,Robotics"
```

默认在输入目录下建立主题文件夹，单篇模式默认使用文件所在目录。可加 `--dest data/library` 指定归档根目录。遇到同名文件时追加 ` (1)`、` (2)` 等序号。程序核对复制前后的内容并更新索引后，才会移除源文件。目录内已直接归入相应主题文件夹的论文会跳过。

```bash
python main.py search_paper "Transformer 的核心架构是什么？" -k 1 --files-only
python -m examples.report --out runs/report.html
```

第一条命令应返回归档后的 `NLP/1706.03762.pdf` 路径。打开 `runs/report.html` 可离线查看当前查询和目录快照。可通过 `--paper` 和 `--image` 更换快照中的查询。快照包含论文片段和图片缩略图，分享前请检查内容。

## 技术实现与边界

| 模块 | 实现 | 选择理由 |
|---|---|---|
| 图文匹配 | [SigLIP 2 B/16](https://huggingface.co/google/siglip2-base-patch16-224) · [ONNX 权重](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX) | 共享 768 维图文空间，支持中文和英文查询。保留 FP32 视觉塔以提高本批数据的细分类别区分度 |
| 文献检索 | [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) · [ONNX 权重](https://huggingface.co/Xenova/multilingual-e5-small) | 使用 `query: ` 和 `passage: ` 前缀、掩码平均池化和归一化。将跨语言相似度与术语命中结合，降低过短片段和密集引用的权重 |
| 文本抽取与分类 | PDFium · E5 | 页内窗口为 288 个 token，相邻窗口重叠 32 个。分类时优先读取首页标题区域和摘要，与主题描述比较，并对明确出现的主题词加权 |
| 索引 | SQLite · NumPy | 保存文件路径、大小、修改时间、页码、片段和向量。按批做余弦检索，无需后台服务。重新导入仅处理新增或已变更文件 |

**使用边界**　无文字层的扫描件请先做 OCR。加密、损坏或不可读的文件会提示失败。若外部程序移动或修改文件，请重新索引。文件变化检测依据大小和修改时间。检索对当前库做精确遍历，适用于本地中小型资料库。分类每篇只选一个主题，跨学科文献建议人工确认。

## 验证

```bash
python -m unittest discover -s tests -v
```

[13 项离线测试](tests/test_labs.py) 覆盖结果完整性、压缩包过滤、视觉近邻排除自身、增量索引、按论文去重、归档预览、同名保护、损坏文件和文件校验失败等情况。测试使用临时目录和小型样例，不下载权重。上文实测由真实模型单独运行。

课程原始数据、模型缓存、索引数据库和个人资料均不随仓库发布。演示截图中的论文节选来自 [Vaswani 等人的原文第 2 页](https://arxiv.org/pdf/1706.03762#page=2)，图像来自课程指定的 COCO128 测试集。
