# Paddy-YOLO · 水稻害虫检测复现项目
### Recreation & Benchmark of “Paddy-YOLO: An accurate method for rice pest detection”

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-8.3.161-00BFFF)
![Dataset](https://img.shields.io/badge/Dataset-R2000%20%C2%B7%2016%20classes-2E8B57)
![Protocol](https://img.shields.io/badge/Protocol-5--Fold%20CV-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

> 本仓库是对 **“Paddy-YOLO: An accurate method for rice pest detection”**（Yong Zheng, Weiheng Zheng, Xia Du；*Computers and Electronics in Agriculture*, Vol. 238, 2025, Article 110777）的**完整复现与横向基准**。
> DOI: [`10.1016/j.compag.2025.110777`](https://doi.org/10.1016/j.compag.2025.110777)
>
> 复现以 **R2000（16 类水稻害虫）** 数据集 + **五折交叉验证** 为统一口径，共跑通 **6 组实验**（基线 / RGG 消融 / IMPDIoU 消融 / 完整版 / 跨系列对照），全部训练在 Kaggle（Tesla T4）完成，结果 CSV 已随仓库提供。
> 本文档聚焦 **过程与实现**（数据、划分、代码改动、六组实验设计与差异、可复现配置、自查问题）；**逐类别的深入数值分析、模型间对比与结论，见配套的 [结果分析篇 `results.md`](./results.md)**（数据源为汇总表 `AAA-r2000-六模型共有指标对比.xlsx`）。

---

## 目录 · Table of Contents

1. [Overview · 概述](#1-overview--概述)
2. [Key Architectural Innovations · 核心架构创新](#2-key-architectural-innovations--核心架构创新)
3. [Repository Structure · 仓库结构](#3-repository-structure--仓库结构)
4. [Environment & Installation · 环境与安装](#4-environment--installation--环境与安装)
5. [Quickstart · 快速开始](#5-quickstart--快速开始)
6. [Dataset · 数据集（R2000）](#6-dataset--数据集r2000)
7. [The 16 Rice Pest Classes · 16 类害虫](#7-the-16-rice-pest-classes--16-类害虫)
8. [Training · 训练](#8-training--训练)
9. [Evaluation · 评估与指标口径](#9-evaluation--评估与指标口径)
10. [Results · 实验结果速览](#10-results--实验结果速览)
11. [Reproducibility Notes · 复现性与自查](#11-reproducibility-notes--复现性与自查)
12. [Citation · 引用](#12-citation--引用)
13. [License · 许可证](#13-license--许可证)

> 📊 **结果分析：** 六模型的详细对比、逐类别分析与结论 → [`results.md`](./results.md)

---

## 1. Overview · 概述

精确、自动化的水稻害虫检测对粮食安全与精准农业至关重要。然而真实稻田环境存在严重挑战：

- 害虫目标**小、伪装性强、易被稻叶遮挡**；
- 光照、天气、密集虫群导致检测精度骤降；
- 农业 IoT 部署对**低时延、小参数量**有硬性要求。

Paddy-YOLO 在 **YOLOv8n** 上引入两处核心改进，试图在“精度 / 速度 / 体积”之间取得更优平衡：

1. **RGG 特征提取模块**：替换 backbone 中的 `C2f` 结构（本实现落在层索引 **2 / 4 / 6 / 8**），用“重参数化 + Ghost 卷积”的瓶颈单元增强多尺度表达能力。
2. **IMPDIoU 边界框回归损失**：用 Inner-MPDIoU 替代原生 CIoU 作为 box 回归损失（**DFL 保留**），改善小目标与重叠目标的定位。

本复现工程在此基础上，进一步做了**严谨的消融实验与跨系列对照**，以回答“每个模块贡献多少、是否依赖预训练、是否比更新系列更强”等问题：

| 编号 | 改动 | 对照对象 | 回答的问题 |
|---|---|---|---|
| ① | YOLOv8n（不改） | —— | 基线是多少 |
| ② | +RGG，**从零训练** | ① vs ② | RGG 结构本身的增益、是否依赖预训练 |
| ③ | +RGG，**部分迁移**预训练 | ② vs ③，① vs ③ | 预训练迁移对 RGG 是否关键 |
| ④ | +IMPDIoU，加载预训练 | ① vs ④ | 单独用 IMPDIoU 的增益 |
| ⑤ | **RGG + IMPDIoU（完整 Paddy-YOLO）** | ①⑤、③⑤、④⑤ | 两模块叠加是否 1+1>2 |
| ⑥ | 官方 **YOLO26n**（跨系列对照） | ① vs ⑥，⑤ vs ⑥ | 新系列模型与论文方案谁更强 |

> 设计逻辑：①②③④⑤ 构成“基线 + 单模块消融（RGG / IMPDIoU）+ 预训练消融 + 完整版”，⑥ 作为“换模型系列的横向对照”，是一套标准的“消融 + 泛化性”叙事结构。

---

## 2. Key Architectural Innovations · 核心架构创新

> 说明：下列结构以**本仓库实际代码**为准（各实验 notebook 内 `%%writefile` 生成的模块）。论文原文的模块命名（RepGG / 5×5 DWConv / DIMIoU-Strategy H 等）与本地实现可能存在细节差异，见 [§11](#11-reproducibility-notes--复现性与自查)，写结果前请对照论文正文逐条核对。

### 2.1 RGG（`C2fRGG`）——重参数化 Ghost 特征提取模块

标准 YOLOv8n 在 P2/4、P3/8、P4/16、P5/32 使用 `C2f`。Paddy-YOLO 将 backbone 中 **层 2 / 4 / 6 / 8** 的 `C2f` 替换为 `C2fRGG`（继承自 `C2f`，只重写瓶颈单元 `m`）。每个瓶颈 `RGGBottleneck` 由 **RepConv → GhostConv3 → GhostConv3** 组成，并带残差短接：

```
                    Input x [B, C, H, W]
                              │
                         ┌────▼─────┐
                         │  RepConv │  (训练: 多分支；部署: 单 3×3)
                         └────┬─────┘
                         ┌────▼─────┐
                         │GhostConv3│  (1×1 + 3×3 DW cheap)
                         └────┬─────┘
                         ┌────▼─────┐
                         │GhostConv3│
                         └────┬─────┘
                              │
                      y = x + f(x)   (shortcut=True 时)
                              │
                          Output │
```

- `RGG_LAYER_IDS = (2, 4, 6, 8)`，训练前用 `install_rgg(net)` 把这 4 层换成 `C2fRGG`；
- 训练后会 `verify_structure(net)` 反查层结构，确保替换真的生效（层位置、neck 仍为标准 `C2f`、Detect 拓扑不变）。

### 2.2 RepConv —— 结构重参数化（Structural Re-parameterization）

`RGGBottleneck` 的第一层使用 Ultralytics 的 `RepConv`：

- **训练阶段**：多分支并行（`3×3 Conv+BN`、`1×1 Conv+BN`、以及尺寸匹配时的 `Identity+BN`）；
- **部署阶段**：通过 `switch_to_deploy()` 数学等价折叠为**单个 3×3 卷积**，推理无额外开销：

$$
W_{\text{fused}} = W_{3\times3} + \operatorname{pad}(W_{1\times1}) + \operatorname{pad}(W_{\text{id}}),\qquad y = W_{\text{fused}} * x + b_{\text{fused}}
$$

### 2.3 GhostConv3 —— 廉价 Ghost 卷积（含 Depthwise）

`GhostConv3` 用“一半标准卷积 + 一半廉价深度卷积”的方式扩张通道、抑制参数：

- **主操作**：`1×1 Conv → BN → SiLU`，产出 `hidden = C2/2` 通道；
- **廉价操作**：`3×3 Depthwise Conv (groups=hidden) → BN → SiLU`；
- **拼接**：`cat(primary, cheap)` 得到完整 `C2` 通道。

> ⚠️ 注意：样例模板描述的是 **5×5** 深度卷积，但本仓库实际代码为 **3×3** 深度卷积（`nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)`）。以代码为准，如需对齐论文请核对卷积核尺寸。

### 2.4 IMPDIoU —— Inner-MPDIoU 边界框回归损失

`IMPDIoUBboxLoss` 替换 `BboxLoss` 的 box 项，**保留 DFL**。核心是 `impdiou_score`：

- **Inner 缩放**：把预测框与 GT 框都绕中心按固定比例 `INNER_RATIO = 1.3` 缩放后再算 IoU：

$$
b_{\text{inner}} = \Big[x_c - \tfrac{w\cdot r}{2},\; y_c - \tfrac{h\cdot r}{2},\; x_c + \tfrac{w\cdot r}{2},\; y_c + \tfrac{h\cdot r}{2}\Big],\quad r=1.3
$$

- **角点距离惩罚**：取**左上角**距离 `d1` 与**右下角**距离 `d2`，用 GT 对角（`w²+h²`）归一化：

$$
\text{IMPDIoU} = \text{IoU}_{\text{inner}} - \frac{d_1^2 + d_2^2}{w_{\text{gt}}^2 + h_{\text{gt}}^2}
$$

$$
\mathcal{L}_{\text{IMPDIoU}} = 1 - \text{IoU}_{\text{inner}} + \frac{d_1^2 + d_2^2}{w_{\text{gt}}^2 + h_{\text{gt}}^2}
$$

> ⚠️ 与本仓库自查相关的两点（务必对照论文）：**① 缩放系数为固定 `1.3`，非样例中的余弦动态曲线 `1.0−0.5·cos(π·IoU)`；② 仅用左上/右下两角，非四角距离之和。** 代码中分数**不截断**到 `[0,1]`，以保留距离惩罚的梯度。

---

## 3. Repository Structure · 仓库结构

```
Paddy-YOLO An accurate method for rice pest detection/
├── R2000/                                  # R2000 数据集（本地副本）
│   ├── images/classID_00 … classID_15/     # 按类别的图片
│   ├── labels/classID_00 … classID_15/     # 与图片一一对应的 YOLO .txt
│   ├── splits/fold_0 … fold_4/             # 五折划分产物
│   │   ├── train.txt / val.txt / test.txt
│   │   └── data.yaml
│   ├── R2000.zip / R2000-163com.zip
│
├── ①r2000-yolov8n/                          # 基线 YOLOv8n
├── ②r2000-yolov8n-rgg（未加载预训练参数）/  # RGG 消融（从零训练）
├── ③r2000-yolov8n-rgg（加载预训练参数）/    # RGG 消融（部分迁移预训练）
├── ④r2000-yolov8n-IMPDIoU/                  # IMPDIoU 消融
├── ⑤r2000-paddyyolo/                        # 完整 Paddy-YOLO
├── ⑥r2000-yolo26n/                          # 官方 YOLO26n 横向对照
│
├── check.py                                 # 数据合法性自检（有/无标签、坐标越界）
├── test_dataset.py                          # 图片↔标签对应 + 抽图可视化自检
├── Fivefoldsplitting.py                     # 本地五折划分
├── Fivefoldsplitting-kaggle.py              # Kaggle 云端五折划分
├── AAA-r2000-六模型共有指标对比.xlsx         # 六模型指标汇总表（结果分析数据源）
├── Zheng et al. - 2025 - Paddy-YOLO ….pdf   # 论文原文
├── README.md                                # 本文档（过程与实现）
└── results.md                               # 结果对比与分析篇（六模型详细分析）
```

每个实验目录内部结构一致：

| 文件 | 内容 |
|---|---|
| `<exp>.ipynb` | 训练 + 五折评估全流程脚本（Kaggle 运行） |
| `*_overall.csv` / `*_overall_result.csv` | 五折整体均值（含 std） |
| `*_perclass.csv` / `*_per_class_result.csv` | 逐类别指标（首行 `all` + 16 类） |
| `*_by_fold.csv`（部分实验） | 逐折明细（便于算 std / 置信区间） |
| `*curve_fold_*.csv`（部分实验） | 逐 epoch 收敛曲线 |
| `*.url` | 对应 Kaggle Notebook 链接 |

---

## 4. Environment & Installation · 环境与安装

### 4.1 运行环境

- **Python**：3.12（Kaggle Notebook，仓库亦兼容 3.10+）
- **Ultralytics**：①②③④⑤ 固定 **`ultralytics==8.3.161`**；⑥ 用较新版本以加载 `yolo26n.pt`
- **PyTorch**：2.0+（Kaggle 提供 CUDA 版本）
- **GPU**：Tesla T4（Kaggle），本地推理可 CPU
- **其他依赖**：`numpy`, `pandas`, `pyyaml`, `opencv-python`（本地自检用）

### 4.2 安装依赖

```bash
pip install ultralytics==8.3.161 pyyaml numpy pandas opencv-python
# PyTorch 建议按官方命令安装对应 CUDA 版本：
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

> 复现一致性提示：baseline① 的历史日志曾显示使用的是 `ultralytics-8.4.23`，与 ②③④⑤ 的 `8.3.161` 不一致。**若要严格对比，请统一到同一版本后重跑**（详见 [§11](#11-reproducibility-notes--复现性与自查)）。

---

## 5. Quickstart · 快速开始

复现流程分三段：**准备数据 → 生成五折 → 打开 notebook 训练评估**。

### 5.1 数据自检（本地）

```bash
python check.py          # 统计有/无标签图片数、类别 ID、坐标越界样本
python test_dataset.py   # 抽查图片↔标签一一对应，随机画 5 张框核对
```

### 5.2 下载 R2000 数据集

```bash
# 方式一：从 Kaggle 下载（需配置 kaggle CLI）
kaggle datasets download -d <owner>/r2000-16cls -p raw_data/ --unzip

# 方式二：直接使用仓库内 R2000/（已含 images/ labels/ splits/）
```

> **方式三（推荐）：Release 附件下载**
> 数据集压缩包体积约 111.8 MB，超过 git 单文件 100 MB 限制，故以 **Release 资产** 形式提供：
> 仓库 **Releases → `r2000-dataset` → `R2000.zip`**
> 直链：`https://github.com/Andyiiii1020/Reproduced-Paddy-YOLO-An-Accurate-Method-for-Rice-Pest-Detection-Comput.-Electron.-Agric.-2025-/releases/download/r2000-dataset/R2000.zip`

### 5.3 生成五折划分

```bash
# 本地划分（写入本地绝对路径）
python Fivefoldsplitting.py

# 云端划分（写入 Kaggle 绝对路径，云端训练用）
python Fivefoldsplitting-kaggle.py
```

### 5.4 打开对应实验 notebook 训练 + 评估

在 Kaggle 依次打开 ①~⑥ 的 `.ipynb`，每个 notebook 均为“**5 fold 循环 → 每折在 test 集评估 → 汇总 overall / perclass**”一体化流程，跑完产出对应 CSV。

---

## 6. Dataset · 数据集（R2000）

### 6.1 来源与结构

- Kaggle R2000 数据集（16 个害虫类别，YOLO 格式，按 `classID_00 … 15` 分目录）。
- 本地结构：

```
R2000/
├── images/classID_00 … classID_15/      # 图片
├── labels/classID_00 … classID_15/      # YOLO .txt 标签（与 images 同构）
└── splits/fold_0 … fold_4/              # 五折划分产物
```

### 6.2 数据清洗原则（仅保留有标签图片）

原始 R2000 存在部分图片**没有对应 `.txt` 标签**。本复现**直接剔除无标签图片**，避免“空标签图片被当作负样本”引入偏移。`check.py` 实测：

| 指标 | 数值 |
|---|---|
| 总图片 | 2024 |
| 有标签（参与训练） | **1523** |
| 无标签（剔除） | 501 |
| 出现过的类别 ID | 0 – 15（完整） |
| 坐标越界样本 | 0 |

### 6.3 五折划分规则

固定 `random.seed(42)`，把所有**有标签**图片打乱后均分 5 份，再轮换：

- `test = fold[i]`，`val = fold[(i+1) % 5]`，其余 3 份为 `train`；
- 每折输出 `train.txt / val.txt / test.txt + data.yaml`；
- 单折约 **train ≈ 915 / val ≈ 304 / test ≈ 304**（`1523 → 304×4 + 307`）。

性质：**五折 test 两两互斥且并集覆盖全样本**，训练永远看不到 test 样本，符合论文“五折交叉验证”的标准做法。

### 6.4 两个划分脚本的差别

| 脚本 | txt 内路径 | `data.yaml` 的 `path` |
|---|---|---|
| `Fivefoldsplitting.py` | 本地绝对路径 | 本地 root |
| `Fivefoldsplitting-kaggle.py` | Kaggle 绝对路径 `/kaggle/input/...` | Kaggle root |

云端实际使用 **kaggle 版**：`train.txt/val.txt/test.txt` 每行是图片**完整绝对路径**，规避“txt 列表 + yaml path 叠加解析”的报错。

---

## 7. The 16 Rice Pest Classes · 16 类害虫

下表类别名与类目归属取自论文 **Table 4**，作为结果解读参考。注意：本仓库 `data.yaml` 目前使用占位名 `class_0 … class_15`，**写论文/图表时请替换为真实类名**。

| Class ID | Class Name | Category |
|---|---|---|
| 0 | rice leaf roller | Lepidoptera |
| 1 | pink rice borer | Lepidoptera |
| 2 | asiatic rice borer | Lepidoptera |
| 3 | yellow rice borer | Lepidoptera |
| 4 | rice leaf caterpillar | Lepidoptera |
| 5 | small brown plant hopper | Hemiptera |
| 6 | white backed plant hopper | Hemiptera |
| 7 | brown plant hopper | Hemiptera |
| 8 | rice leaf hopper | Hemiptera |
| 9 | rice gall midge | Diptera |
| 10 | paddy stem maggot | Diptera |
| 11 | rice stem fly | Diptera |
| 12 | grain spreader thrips | Thysanoptera |
| 13 | rice weevil | Coleoptera |
| 14 | rice shell pest | Coleoptera |
| 15 | melanitis leda | Lepidoptera |

---

## 8. Training · 训练

六组实验共用同一“外层骨架”，保证可比性——各 notebook 的 `SEED / EPOCHS / BATCH / IMGSZ / OPTIMIZER / LR0` 完全一致。**⑤ 完整版显式设置**了 `lrf / weight_decay / momentum / cos_lr`；其余实验沿用 Ultralytics 默认值（若与论文表不一致请自行补齐）。

### 8.1 论文 / 复现超参数

| 超参数 | 取值 | 说明 |
|---|---|---|
| Optimizer | `AdamW` | Adam with decoupled weight decay |
| 初始学习率 `lr0` | 0.01 | 基础学习率 |
| 最终学习率比 `lrf` | 0.01 | `lr_final = lr0 × lrf`（⑤ 显式） |
| Momentum | 0.937 | 动量参数（⑤ 显式） |
| Weight Decay | 0.0005 | L2 正则（⑤ 显式） |
| Epochs | 300 | 完整训练轮数 |
| Batch Size | 32 | 训练批大小 |
| Image Size `imgsz` | 640 | 输入分辨率 |
| 随机种子 `seed` | 42 | `random / numpy / torch / cuda` 全部固定 |
| `cos_lr` | False | 余弦退火开关（⑤ 显式关闭） |
| DIMIoU/IMPDIoU 缩放 | `INNER_RATIO = 1.3` | Inner 缩放固定比例 |

### 8.2 预训练语义（易混点，务必区分）

| 编号 | 预训练方式 | 说明 |
|---|---|---|
| ① | **完全加载** `yolov8n.pt` | `YOLO("yolov8n.pt")` 原生加载 |
| ② | **从零训练** | `pretrained=False`，随机初始化 RGG 结构 |
| ③ | **部分迁移** | 自定义 `RGGTrainer` 把 `yolov8n.pt` 中**形状匹配**的权重复制进来（RGG 层结构改变，无法全量对齐） |
| ④ | **完全加载** `yolov8n.pt` | 仅改损失，结构不变 |
| ⑤ | **部分迁移** | 同 ③，`transfer_pretrained` 迁移匹配权重 |
| ⑥ | **完全加载** `yolo26n.pt` | 换成新系列权重 |

> 因结构改动位置不同，③/⑤ 的“加载预训练”**不是 100% 权重对齐**，而是“能匹配多少加载多少”。写论文时必须清晰表述为“**完全加载（①④⑥）/ 部分迁移（③⑤）/ 从零训练（②）**”，否则会被质疑“预训练没对齐怎么能算加载了预训练”。

### 8.3 完整版首轮自检

⑤ 完整版在**首轮训练结束后**运行 `verify_actual_training`，断言真正用于反传的模型中：`criterion` 是 `IMPDIoUDetectionLoss`、`bbox_loss` 是 `IMPDIoUBboxLoss`、`tloss` 有限，否则直接报错——**防止“改了却没生效”**。加载 `best.pt` 后再 `verify_structure()` 复检一次结构。

---

## 9. Evaluation · 评估与指标口径

所有实验统一输出同一组指标：`P → R → mAP50 → mAP50-95 → F1`，外加：

- `TPI_ms`：单张推理耗时（ms，`metrics.speed["inference"]`）；
- `GFLOPs`：用 `get_flops` 在固定 `imgsz` 下测（**推理前、未融合口径**）。

### 9.1 评估方式

每折训练完成后加载该折 `best.pt`，在**该折 test 集**上 `val(split="test")`，再对 5 折取均值（部分实验给出 std）。

### 9.2 F1 计算口径

$$
F_1 = \frac{2PR}{P + R + \epsilon},\quad \epsilon = 10^{-8}
$$

在**类别层面、每折单独计算**后再对 5 折求均值（与 P/R 的“先每折后平均”一致），**不是**把所有折预测拼起来算一次 micro/macro 平均。两种口径结果不同，论文方法部分需写明。

### 9.3 统一产物

- `<exp>_overall.csv`：整体（五折均值 + std）；
- `<exp>_perclass.csv`：逐类别（首行 `all`，之后按 `class_id` 0..15 升序）；
- 逐折明细 `*_by_fold.csv`、逐 epoch 曲线 `*curve_fold_*.csv`（部分实验提供）。

---

## 10. Results · 实验结果速览

> 以下为仓库内 `*_overall.csv` 的**实测五折均值**，供速览。**完整的逐项对比、逐类别分析、稳定性与结论，见配套 [`results.md`](./results.md)**；其数据源为汇总表 **`AAA-r2000-六模型共有指标对比.xlsx`**。

| 编号 | 模型 | P | R | mAP@50 | mAP@50-95 | F1 | TPI (ms) | GFLOPs |
|---|---|---|---|---|---|---|---|---|
| ① | YOLOv8n（基线） | 0.6511 | 0.5673 | 0.6107 | 0.4434 | 0.6049 | 3.797 | — |
| ② | +RGG（从零训练） | 0.5368 | 0.4913 | 0.5073 | 0.3459 | 0.5113 | 4.129 | 7.599 |
| ③ | +RGG（部分迁移） | 0.5864 | 0.5602 | 0.5745 | 0.3922 | 0.5715 | 3.772 | 7.702 |
| ④ | +IMPDIoU | 0.6517 | 0.5765 | 0.6232 | 0.4633 | 0.6077 | 3.827 | — |
| ⑤ | **Paddy-YOLO（完整）** | 0.5933 | 0.5073 | 0.5642 | 0.3811 | 0.5440 | 3.893 | 7.702 |
| ⑥ | YOLO26n（跨系列） | 0.6490 | 0.5932 | 0.6322 | 0.4736 | 0.6176 | 3.927 | 6.068 |

**要点速读：**

- 单模块消融中，**④ +IMPDIoU** 相对基线① 有稳定提升（mAP50 0.6107→0.6232，mAP50-95 0.4434→0.4633）；
- **② 从零训练的 RGG** 明显弱于基线，**③ 部分迁移**后回升，说明 RGG 结构对预训练迁移较敏感；
- **⑤ 完整版**在本复现口径下**未超过单模块消融**（甚至低于 ③ / ④），两模块叠加未出现预期的“1+1>2”；
- **⑥ YOLO26n** 在同等数据下整体最优，可作为“更强骨干/更新系列”的参照上限。
- `GFLOPs` 中 ① 早期未记录、④ 未采集，故以 `—` 标注；`INNER_RATIO=1.3` 等细节见 [§2.4](#24-impdiou--inner-mpdiou-边界框回归损失)。

> 结论仅代表**本复现工程**在 R2000 + 五折 + 固定超参下的结果；与论文报告的数值差异需结合 [§11](#11-reproducibility-notes--复现性与自查) 的归因逐条讨论。

---

## 11. Reproducibility Notes · 复现性与自查

以下为逐 notebook 复核后发现的、可能影响**可比性 / 可复现性**的问题，按严重度排序（这些问题在配套 [`results.md`](./results.md) 的结论中已被纳入考量；正式对外报告前建议优先处理版本、权重、结构与损失实现的一致性问题）。

### 🔴 高：`ultralytics` 版本不统一
- 基线① 历史日志显示 `ultralytics-8.4.23`，而 ②③④⑤ 强制 `==8.3.161`，⑥ 为较新版本。
- 后果：`val/predict` 内部损失、NMS、metrics 实现可能跨版本微变，**“同一套评估”并非同一份代码**。
- **建议**：统一版本后重跑 ①（或显式标注 ① 所用版本）。

### 🔴 高：预训练语义不一致
- ②=`False`，③⑤=部分迁移，④⑥=完全加载（见 [§8.2](#82-预训练语义易混点务必区分)）。
- 后果：论文若笼统写“都加载了预训练”会不严谨。
- **建议**：结果中明确区分“完全加载 / 部分迁移 / 从零训练”。

### 🟠 中：`data.yaml` 的 `path` 与 `train.txt` 前缀账号不一致
- `Fivefoldsplitting-kaggle.py` 使用 `fhkkgff`，仓库内 `data.yaml`/`train.txt` 为 `lt397246932`。
- 只要按 txt 绝对路径读取，云端可运行；但**本地重跑或换账号**会炸。
- **建议**：让划分脚本 root、`data.yaml` 的 `path`、`train.txt` 前缀三者一致（最稳是重跑一次划分再上传）。

### 🟠 中：指标“先每折后平均”口径需写清
- 现实现为每折算 P/R/F1/mAP 再对 5 折取均值，非 micro/macro 合并（见 [§9.2](#92-f1-计算口径)）。论文方法部分需注明。

### 🟡 低：硬编码本地绝对路径
- `Fivefoldsplitting.py` / `check.py` 的 `root` 写死本地路径。建议改为环境变量或命令行参数。

### 🟡 低：`GFLOPs` / `TPI_ms` 测量口径不齐
- ②③⑤ 标注“推理前、未融合口径”，①④⑥ 的 `get_flops` 调用时机略有差异。建议统一在同一位置测量并注明是否含 NMS。

### 🟡 低：类别名为占位符 `class_0..15`
- 逐类别表需替换为 R2000 真实害虫名（见 [§7](#7-the-16-rice-pest-classes--16-类害虫)）。

### ℹ️ 与论文原文的差异（需逐条核对）
- 本仓库 `INNER_RATIO=1.3` 固定比例、两角距离惩罚的 **IMPDIoU**，与论文/样例中所述的“四角 + 余弦动态比例（Strategy H）”存在差异；
- Ghost 廉价卷积为 **3×3** 深度卷积（非 5×5）；
- RGG 精确结构、超参、划分比例等，均需对照论文正文核实，**以论文为准修改后再重跑**。

### 本次复现的主要教训与改进清单

本次六组实验能呈现有价值的趋势，但也暴露出“跑通代码”与“严格复现论文”之间的差别。以下因素会改变结果解释，正式报告时应逐项核查并记录。

| 问题 | 本次观察到的情况 | 对结果的影响 | 建议做法 |
|---|---|---|---|
| **框架版本不一致** | ① 历史日志为 `ultralytics 8.4.23`；②③④⑤ 使用 `8.3.161`；⑥ YOLO26n 又使用较新的兼容版本 | 默认训练策略、损失细节、数据增强、验证/NMS 和指标实现可能不同，跨版本结果不再是严格同条件对照 | 固定 Python、PyTorch、CUDA、Ultralytics 全套版本；每次运行保存 `pip freeze`、显卡信息与代码提交号。YOLO26n 如必须用新版本，应明确标为跨版本外部参照，不与 YOLOv8 消融作严格因果比较 |
| **预训练权重加载语义不同** | ①④ 完整加载 YOLOv8n；② 从零训练；③⑤ 对形状匹配的参数部分迁移；⑥ 加载 YOLO26n 权重 | “加载预训练”并非同一种处理；③⑤ 未迁移到结构变化的 RGG 层，不能把差异单独归因为模块效果 | 报告必须区分“全量加载 / 部分迁移 / 从零训练”；输出每折权重迁移总数、按 backbone/neck/head 分组的覆盖率及未匹配层清单。最好补做“相同架构、相同初始化方案”的配对消融 |
| **模型结构/参数量未完全对齐** | 改成 `C2fRGG` 后，层内部结构、参数张量形状、参数量和 FLOPs 都变化；各实验并非同一个模型只切换一个因素。YOLO26n 更是不同系列、不同架构 | 精度变化同时混合了结构、容量、初始化和计算量影响，无法仅凭六行总表证明某个模块是唯一原因 | 每个模型导出并归档 YAML/模型摘要、总参数量、可训练参数量、GFLOPs、Detect 层配置和权重覆盖率；逐层核对“除目标改动外完全相同”。跨系列比较定位为应用基准，不作为单因素消融 |
| **损失实现与论文描述有差异** | 当前 IMPDIoU 使用固定 `ratio=1.3` 和左上/右下两角距离；README 样例描述的动态比例/四角距离及 Ghost 5×5 也不等于仓库实际代码（实际为 3×3） | 结果准确描述的是“本仓库实现”，不能直接宣称逐公式复现了论文方法 | 按论文原文、公式和官方实现建立逐项核对表；确认内框比例、IoU 计算、距离项/归一化、损失缩放与 Ghost 核大小后再命名和报告。若无法确认，明确写“实现变体” |
| **训练超参数显式程度不一致** | 共同设置了 300 epoch、batch 32、imgsz 640、AdamW、lr0 0.01、seed 42；但⑤显式指定 `lrf / weight_decay / momentum / cos_lr`，其它实验部分沿用框架默认值 | “同一超参”不等于“同一实际超参”；框架默认值可能随版本变化。训练轮数相同也不能保证优化轨迹相同 | 把全部训练参数写入同一份配置并传给六组实验；保存训练最终解析后的完整 args；禁用隐式默认值，记录 warmup、scheduler、mosaic、close_mosaic、AMP、batch accumulation 等 |
| **数据划分路径与复现元信息** | 五折脚本包含本地绝对路径及 Kaggle 用户路径；脚本、`data.yaml`、txt 列表中的根目录曾出现账号不一致 | 换机器/账号时可能读到错误数据或直接失败；结果不一定对应声称的数据切分 | 划分后保存每折 train/val/test 文件清单及文件哈希；检查五折 test 互斥、并集覆盖、train/val/test 无交叉；改用命令行参数/相对路径，保存数据集版本与有效样本数 |
| **类别名称与数据统计** | `data.yaml` 使用 `class_0..15` 占位名；数据统计发现 2024 张图片中 1523 张有标签、501 张无标签且被剔除 | 逐类别结论需谨慎映射；剔除无标注样本与原论文的数据筛选若不同，会改变样本分布 | 固化并发布类别 ID 到名称映射；说明无标签图片的处理规则；按类别报告样本数和目标框数，核对各折类别分布 |
| **评估聚合口径不统一/未完整记录** | xlsx 只保留六模型共有字段；① 未记录折数，部分模型无 std；④ 不同汇总文件的 all-F1 存在聚合口径差异 | 只看均值无法估计波动；不同 F1 计算/聚合方式会造成表间数字看似不一致 | 保留逐折原始结果；统一定义宏/微平均与 F1 计算顺序；所有指标由同一脚本从逐折结果生成，并在表注写清公式和折数。报告 mean±std，必要时做配对检验 |
| **速度与复杂度测量环境** | TPI 约在不同 notebook/模型加载流程中测得，GFLOPs 有未记录或填 0 的情况；时延还受 GPU、预热、batch、精度与同步影响 | 数值不能直接当作严格速度排名；`0.0 GFLOPs` 是缺失值而非零计算量 | 统一 GPU、输入尺寸、batch=1、精度、预热次数、重复次数、同步计时和是否含预处理/NMS；缺失统一写 `N/A`，避免用 0 代替。区分参数量、FLOPs 与端到端时延 |
| **随机性与重复试验** | 当前主要固定 seed=42，每个 fold 单次训练；仅⑤⑥已有完整折间 std | 五折反映数据划分变化，但不完全覆盖初始化、算子非确定性等训练随机性；小幅差异可能不显著 | 重要对比至少使用多个随机种子；保存每折 seed 与日志；结论区分“观察到的数值差异”和“统计显著提升” |

#### 下一轮复现建议流程

1. **先冻结协议**：锁定论文公式、模型 YAML、类别映射、数据版本/筛选规则、五折索引、软件和硬件环境。
2. **再做结构审计**：对每个模型导出参数量、FLOPs、层级摘要、预训练覆盖率；确认除预定变量外没有其它差异。
3. **再跑公平消融**：保持相同训练 args、初始化和折划分，一次只改变一个因素；完整 Paddy-YOLO 再作为组合实验。
4. **保留原始证据**：逐折 metrics、训练 args、日志、权重哈希、环境清单、预测速度测量脚本与数据清单都一并归档。
5. **最后再下结论**：以同口径的均值±标准差为依据；把 YOLO26n 作为跨架构的实用基准，而不是与 YOLOv8 消融混为同一因果比较。

> 因此，当前结果最稳妥的表述是：**本次实现和实验设置下观察到的比较趋势**，而非严格证明论文方法的因果增益或对论文数值的完全复现。结果细节与解释见配套 [`results.md`](./results.md)。

---

## 12. Citation · 引用

若使用本项目或复现结果，请引用原论文：

```bibtex
@article{zheng2025paddy,
  title   = {Paddy-YOLO: An accurate method for rice pest detection},
  author  = {Zheng, Yong and Zheng, Weiheng and Du, Xia},
  journal = {Computers and Electronics in Agriculture},
  volume  = {238},
  pages   = {110777},
  year    = {2025},
  publisher = {Elsevier},
  doi     = {10.1016/j.compag.2025.110777}
}
```

---

## 13. License · 许可证

本项目代码与复现脚本采用 **MIT License**。数据集（R2000）与论文版权的使用请遵循其各自原始许可条款。

---

*本文档记录复现过程与可复现配置；所有逐类别数值对比、消融归因与结论见配套 [`results.md`](./results.md)。如需将 [§11](#11-reproducibility-notes--复现性与自查) 的修复直接落到代码里，或按论文正文逐条核对差异项，可继续提出。*
