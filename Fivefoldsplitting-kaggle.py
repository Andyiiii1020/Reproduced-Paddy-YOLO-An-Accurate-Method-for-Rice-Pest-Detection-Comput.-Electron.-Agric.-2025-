"""
五折数据集划分脚本（适配 Kaggle + Ultralytics 新版本）
功能：
1. 递归扫描 images 文件夹，只保留存在对应标签 txt 的图片
2. 固定随机种子 seed=42，保证每次划分结果一致，方便复现实验
3. 划分规则：一共 5 个 fold，一轮中 3 折训练、1 折验证、1 折测试，依次轮换
4. 生成 train.txt / val.txt / test.txt：写入 Kaggle 上图片的完整绝对路径
   解决新版 ultralytics 读取 txt 列表时不再叠加 yaml path 的路径报错问题
5. 每个 fold 生成一份独立 data.yaml，可直接给 YOLO 训练加载
"""
import os
import random
import yaml

# 本地根目录（运行划分脚本时，自己电脑上的数据集路径）
root = r"D:/Desktop/CV Project/Paddy-YOLO An accurate method for rice pest detection/R2000"
# Kaggle 数据集挂载根路径（上传数据集后在 Kaggle 里的固定路径）
kaggle_root = "/kaggle/input/datasets/fhkkgff/r2000-16cls"

# 本地图片文件夹、标签文件夹、输出划分结果文件夹
img_dir = os.path.join(root, "images")
label_dir = os.path.join(root, "labels")
out_split = os.path.join(root, "splits")
os.makedirs(out_split, exist_ok=True)

# 固定随机种子，保证划分可复现
random.seed(42)

img_list = []
# 递归遍历所有子文件夹收集图片
for root_dir, _, files in os.walk(img_dir):
    for f in files:
        # 只筛选图片后缀
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            # 得到图片相对于 img_dir 的相对路径
            rel = os.path.relpath(os.path.join(root_dir, f), img_dir)
            # 拼接对应的标签路径，过滤掉没有标签的图片
            txt_path = os.path.join(label_dir, os.path.splitext(rel)[0] + ".txt")
            if os.path.exists(txt_path):
                img_list.append(rel)

# 打乱图片顺序
random.shuffle(img_list)
n = len(img_list)
fold_size = n // 5
folds = []
# 切分成 5 份 fold
for i in range(5):
    if i == 4:
        folds.append(img_list[i * fold_size:])
    else:
        folds.append(img_list[i * fold_size: (i + 1) * fold_size])


def write_txt(save_path, rels):
    """写入 txt 文件，每一行输出 Kaggle 完整图片绝对路径"""
    with open(save_path, "w", encoding="utf-8") as fw:
        for r in rels:
            # 拼接 Kaggle 全路径，统一斜杠格式
            full_img_kaggle = os.path.join(kaggle_root, "images", r).replace("\\", "/")
            fw.write(full_img_kaggle + "\n")


# 循环轮换：test 为当前测试折，val 为下一个折作为验证集，剩下全部训练
for test_idx in range(5):
    val_idx = (test_idx + 1) % 5
    train_list = []
    for k in range(5):
        if k != test_idx and k != val_idx:
            train_list.extend(folds[k])
    val_list = folds[val_idx]
    test_list = folds[test_idx]

    # 当前 fold 输出目录
    fold_dir = os.path.join(out_split, f"fold_{test_idx}")
    os.makedirs(fold_dir, exist_ok=True)

    # 写入三个划分列表
    write_txt(os.path.join(fold_dir, "train.txt"), train_list)
    write_txt(os.path.join(fold_dir, "val.txt"), val_list)
    write_txt(os.path.join(fold_dir, "test.txt"), test_list)

    # 构造 yaml 配置，path 为数据集根，train/val/test 指向对应的 txt 文件（相对数据集根）
    rel_prefix = f"splits/fold_{test_idx}"
    data_cfg = {
        "path": kaggle_root,
        "train": f"{rel_prefix}/train.txt",
        "val": f"{rel_prefix}/val.txt",
        "test": f"{rel_prefix}/test.txt",
        "nc": 16,
        "names": {i: f"class_{i}" for i in range(16)}
    }
    with open(os.path.join(fold_dir, "data.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(data_cfg, f, sort_keys=False)

    # 打印每个 fold 的样本数量
    print(f"fold {test_idx} | train:{len(train_list)} val:{len(val_list)} test:{len(test_list)}")
