# 1. 检查图片、标签是否一一对应
# 2. 随机抽图，把框画出来看是否正确
# 3. 统计类别 ID,看有没有异常
import os
import random
import cv2
import numpy as np

root="D:/Desktop/CV Project/Paddy-YOLO An accurate method for rice pest detection/R2000"
img_dir=os.path.join(root,"images")
label_dir=os.path.join(root,"labels")

def draw_yolo_box(img,label_path):
    h,w=img.shape[:2]
    if not os.path.exists(label_path):
        return img
    with open(label_path,"r") as f:
        lines=f.readlines()
    for line in lines:
        line=line.strip()
        if not line:
            continue
        cls_id,xc,yc,bw,bh=map(float,line.split())
        cls_id=int(cls_id)
        #yolo归一化坐标转像素,OpenCV 的图像坐标系原点在左上角！
        x1=int((xc-bw/2)*w)
        x2=int((xc+bw/2)*w)
        y1=int((yc-bh/2)*h)
        y2=int((yc+bh/2)*h)
        #(255,0,0)蓝，(0,255,0)绿，(0,0,255)红，2表示横线粗细
        cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(img,f"{cls_id}",(x1,y1-5),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)
    return img

#收集所有图片
img_list=[]
for root_dir,_,files in os.walk(img_dir):
    for f in files:
        if f.lower().endswith((".jpg",".jpeg",".png")):
            full_img_path=os.path.join(root_dir,f)
            img_list.append(full_img_path)
print(f"共找到图片数量:{len(img_list)}")

#检查图片没有标签、标签没有图片
all_cls=set()
missing_label=[]
for img_name in img_list:
    #从图片相对路径映射到标签，适配对称文件夹
    rel=os.path.relpath(img_name,img_dir)
    rel_txt=os.path.splitext(rel)[0]+".txt"
    label_path=os.path.join(label_dir,rel_txt)
    if not os.path.exists(label_path):
        missing_label.append(img_name)
    else:
        with open(label_path,"r") as f:
            for line in f:
                parts=line.strip().split()
                if len(parts)>=1:
                    all_cls.add(int(parts[0]))
#print(f"缺失标签的图片：{missing_label}")
print(f"缺失标签的图片数量{len(missing_label)}")
print(f"缺失标签的图片(前10张)：{missing_label[:10]}")
print(f"出现过的所有类别id:{sorted(all_cls)}")

#随机抽五张可视化
random.shuffle(img_list)
for img_name in img_list[:5]:
    img_path=img_name
    rel=os.path.relpath(img_name,img_dir)
    rel_txt=os.path.splitext(rel)[0]+".txt"
    label_path=os.path.join(label_dir,rel_txt)
    img=cv2.imread(img_path)
    if img is None:
        print(f"读取失败：{img_name}")
        continue
    img=draw_yolo_box(img,label_path)
    cv2.imshow("check",img)
    cv2.waitKey(0)
cv2.destroyAllWindows()