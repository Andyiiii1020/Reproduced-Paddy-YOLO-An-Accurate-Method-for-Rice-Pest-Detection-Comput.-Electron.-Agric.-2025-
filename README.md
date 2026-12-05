# Reproduced-Paddy-YOLO-An-Accurate-Method-for-Rice-Pest-Detection-Comput.-Electron.-Agric.-2025-
Reproduced *Paddy-YOLO: An Accurate Method for Rice Pest Detection* (Comput. Electron. Agric., 2025)
## 第一步：检查数据集格式

确认是 YOLO 标准格式：

```
R2000/
├── images/
│   └── 所有图片
└── labels/
    └── 同名txt标签，格式：class_id xc yc w h（归一化）
```

- 先跑一小段可视化脚本，随机抽几张图把框画出来，确认标签没有错、类别 id 对得上。
- 统计类别数量，和论文核对是不是一致。

## 第二步：做五折划分（重点，和论文对齐）

论文规则：一共 5 份，每一轮：3 份 train，1 份 val，1 份 test

1. 把全部图片 + 标签打乱，分成 5 个互不重叠的子集 fold0～fold4
2. 循环 5 次：
   - 第 i 轮：剩下 3 个 fold → train；一个 fold → val；剩下一个 fold → test
   - 每一轮单独生成一份 `yaml`，或者训练脚本里动态指定这一轮的 train/val/test 路径
3. 保存划分记录，保证 5 折固定、可复现（固定随机种子！）

> 
> 不要随机划分 5 次，要一次性分好 5 个 fold，轮换使用。

## 第三步：基线跑通（先跑原生 YOLOv8n）

先不加任何改进，跑基线，拿到基线 mAP 等指标。

- 环境：ultralytics 版本固定，记下来版本号
- 超参尽量贴近论文给出的训练参数（batch、epoch、优化器、学习率、数据增强）
- 每一折单独训练：每折自己 val 保存 best，最后在自己 test 上评估
- 5 折跑完，算出基线的平均 mAP、F1 等，记下来，后面对比改进版

## 第四步：实现论文里的改进模块（Paddy-YOLO）

按论文顺序改：

1. **RGG 模块**：替换 C2f 里面 Bottleneck → RGG Bottleneck（RepConv + GhostConv 那部分）
2. **损失函数替换**：把默认 CIoU 换成论文的 IMPDIoU（Inner + MPDIoU）
3. **数据增强**：复现论文写的增强策略（Albumentations 那部分，概率、操作和论文保持一致）
4. 在 yaml / 模型定义里加载你改好的模块

改完之后，同样走一遍五折流程：每折独立训练、val 选 best、test 评估，记录 5 折结果求平均。

## 第五步：对比 + 消融实验

- 基线 vs Paddy-YOLO：mAP、FLOPs、参数量、FPS 对比
- 如果论文有消融，就按论文设置做消融：
  - 只加 RGG
  - 只换 IMPDIoU
  - 两个一起加（完整 Paddy-YOLO）
  看每一项带来的提升，用来写论文结果和分析。

## 第六步：结果整理 + 绘图

- 保存每折的指标、训练日志
- 画 PR 曲线、loss 曲线、对比柱状图
- 可以做 LayerCAM 可视化，用来辅助说明模型关注区域

## 优先级提醒（避坑）

1. 先保证基线能稳定跑、指标合理，不要一上来就堆改进；基线跑崩了，后面改进结果没有意义。
2. 随机种子固定，不然五折结果波动大，对比无效。
3. test 集只用来最后评估，**绝对不能拿 test 调参、选模型**。
