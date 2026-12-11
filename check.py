# 统计：有标签的图片数量，检查标签里有没有非法坐标（大于 1、负数)
import os
import numpy as np

root = r"D:/Desktop/CV Project/Paddy-YOLO An accurate method for rice pest detection/R2000"
img_dir = os.path.join(root, "images")
label_dir = os.path.join(root, "labels")

img_list = []
for root_dir, _, files in os.walk(img_dir):
    for f in files:
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            img_list.append(os.path.join(root_dir, f))

has_label = 0
no_label = 0
bad_coord = []
all_cls = set()

for img_path in img_list:
    rel = os.path.relpath(img_path, img_dir)
    txt_name = os.path.splitext(rel)[0] + ".txt"
    txt_path = os.path.join(label_dir, txt_name)
    if not os.path.exists(txt_path):
        no_label += 1
        continue
    has_label += 1
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = list(map(float, line.split()))
            c, xc, yc, w, h = parts[:5]
            c = int(c)
            all_cls.add(c)
            # 归一化坐标校验
            if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1 and 0 < h <= 1):
                bad_coord.append((img_path, line))

print(f"总图片：{len(img_list)}")
print(f"有标签：{has_label}")
print(f"无标签：{no_label}")
print(f"类别ID列表：{sorted(all_cls)}")
print(f"坐标异常的样本数量：{len(bad_coord)}")
if bad_coord:
    print("前几条异常：", bad_coord[:3])
