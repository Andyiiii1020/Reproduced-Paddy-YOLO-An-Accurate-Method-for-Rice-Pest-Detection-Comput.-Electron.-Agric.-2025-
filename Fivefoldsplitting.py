#五折划分代码，固定随机种子，一次性分成 5 个 fold,每折轮换:3 折 train,1 折 val,1 折 test。会输出 5 份 yaml,适合 ultralytics 直接训练。
import os
import random
import yaml

root = r"D:/Desktop/CV Project/Paddy-YOLO An accurate method for rice pest detection/R2000"
img_dir = os.path.join(root, "images")
label_dir = os.path.join(root, "labels")
out_split = os.path.join(root, "splits")
os.makedirs(out_split, exist_ok=True)

random.seed(42)  # 固定种子，保证可复现

# 只收集【有标签】的图片
img_list = []
for root_dir, _, files in os.walk(img_dir):
    for f in files:
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            rel = os.path.relpath(os.path.join(root_dir, f), img_dir)
            txt_path = os.path.join(label_dir, os.path.splitext(rel)[0] + ".txt")
            if os.path.exists(txt_path):
                img_list.append(rel)

random.shuffle(img_list)
n = len(img_list)
fold_size = n // 5
folds = []
for i in range(5):
    if i == 4:
        folds.append(img_list[i * fold_size:])
    else:
        folds.append(img_list[i * fold_size: (i + 1) * fold_size])

# 轮换：每一轮，一个fold=test，一个fold=val，剩下3个train
for test_idx in range(5):
    val_idx = (test_idx + 1) % 5
    train_list = []
    for k in range(5):
        if k != test_idx and k != val_idx:
            train_list.extend(folds[k])
    val_list = folds[val_idx]
    test_list = folds[test_idx]

    def write_txt(save_path, rels):
        with open(save_path, "w", encoding="utf-8") as fw:
            for r in rels:
                fw.write(os.path.join(img_dir, r).replace("\\", "/") + "\n")

    fold_dir = os.path.join(out_split, f"fold_{test_idx}")
    os.makedirs(fold_dir, exist_ok=True)
    write_txt(os.path.join(fold_dir, "train.txt"), train_list)
    write_txt(os.path.join(fold_dir, "val.txt"), val_list)
    write_txt(os.path.join(fold_dir, "test.txt"), test_list)

    # 生成yaml，ultralytics 加载用
    data_cfg = {
        "path": root.replace("\\", "/"),
        "train": os.path.join(fold_dir, "train.txt").replace("\\", "/"),
        "val": os.path.join(fold_dir, "val.txt").replace("\\", "/"),
        "test": os.path.join(fold_dir, "test.txt").replace("\\", "/"),
        "nc": 16,
        "names": {i: f"class_{i}" for i in range(16)}
    }
    with open(os.path.join(fold_dir, "data.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(data_cfg, f, sort_keys=False)
    print(f"fold {test_idx} | train:{len(train_list)} val:{len(val_list)} test:{len(test_list)}")