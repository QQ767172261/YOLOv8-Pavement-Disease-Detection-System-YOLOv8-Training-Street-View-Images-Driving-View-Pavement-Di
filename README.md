基于街景影像的驾驶视角路面病害检测数据集。从baidu地图获取的8000张街景影像，对超过20,000个路面病害进行了标注。该数据集涵盖了某首都共5个区，包括多种城市道路类型和路面状况。所标注的路面病害共包括六种病害类别和一种易混淆的非混凝土路面类型，类别：纵向裂缝、横向裂缝、龟裂、坑槽、纵向修补、横向修补和井盖。2.7GB数据量，yolo格式标注。

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4ed606238a6249cfa6a7d963da92af04.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ea1a1dccbe544ca98bff3ec85c4708d9.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/aedf43a74a964e03b0800c155945a7ec.png)
 **基于街景影像的驾驶视角路面病害检测数据集**（8000 张图像，20,000+ 标注，7 类目标，YOLO 格式）构建完整 **YOLOv8 路面病害检测系统** ，包含：

- ✅ 数据集说明与目录结构  
- ✅ `dataset.yaml` 配置  
- ✅ YOLOv8 训练代码（支持多尺度、早停、验证）  
- ✅ 推理（单图 / 视频 / 批量）  
- ✅ 可视化评估（mAP、混淆矩阵）  
- ✅ 简易部署方案（ONNX + OpenCV）

---

## 📌 一、数据集概览

| 属性 | 内容 |
|------|------|
| 图像数量 | 8000 张（百度街景，驾驶视角） |
| 总标注数 | >20,000 个 |
| 覆盖区域 | 某首都 5 个行政区 |
| 道路类型 | 城市主干道、次干道、支路等 |
| 数据量 | 2.7 GB |
| 标注格式 | YOLO（`.txt`） |
| 类别数 | 7 类 |

### 🏷️ 类别定义（7 类）

| ID | 类别名称（英文）     | 中文含义         | 说明 |
|----|----------------------|------------------|------|
| 0  | `longitudinal_crack` | 纵向裂缝         | 沿行车方向的裂缝 |
| 1  | `transverse_crack`   | 横向裂缝         | 垂直于行车方向的裂缝 |
| 2  | `alligator_crack`    | 龟裂             | 网状密集裂缝 |
| 3  | `pothole`            | 坑槽             | 路面缺失形成的凹坑 |
| 4  | `longitudinal_repair`| 纵向修补         | 纵向裂缝修补痕迹 |
| 5  | `transverse_repair`  | 横向修补         | 横向裂缝修补痕迹 |
| 6  | `manhole`            | 井盖             | 易混淆的非病害目标（用于抑制误报） |

> 💡 **注意**：井盖虽非病害，但常被误检为坑槽，保留有助于提升模型鲁棒性。

---

## 🗂️ 二、数据目录结构（推荐）

```
pavement_dataset/
├── images/
│   ├── train/    # ~7200 张
│   └── val/      # ~800 张（建议 9:1 划分）
├── labels/
│   ├── train/
│   └── val/
└── dataset.yaml
```

> 若尚未划分验证集，请使用以下脚本自动划分：

```python
# split_pavement.py
import os
import random
import shutil
from pathlib import Path

img_dir = "original/images"
label_dir = "original/labels"
out_dir = "pavement_dataset"

Path(out_dir).mkdir(exist_ok=True)
for split in ["images/train", "images/val", "labels/train", "labels/val"]:
    Path(out_dir, split).mkdir(parents=True, exist_ok=True)

imgs = list(Path(img_dir).glob("*.jpg"))
random.shuffle(imgs)
n_val = int(len(imgs) * 0.1)

for i, img in enumerate(imgs):
    lbl = Path(label_dir) / (img.stem + ".txt")
    if not lbl.exists():
        continue
    split = "val" if i < n_val else "train"
    shutil.copy(img, Path(out_dir) / "images" / split / img.name)
    shutil.copy(lbl, Path(out_dir) / "labels" / split / lbl.name)
```

---

## 📄 三、`dataset.yaml` 配置文件

```yaml
# pavement_dataset/dataset.yaml
path: /your/absolute/path/to/pavement_dataset
train: images/train
val: images/val

nc: 7
names: [
  'longitudinal_crack',
  'transverse_crack',
  'alligator_crack',
  'pothole',
  'longitudinal_repair',
  'transverse_repair',
  'manhole'
]
```

---

## 🧪 四、YOLOv8 完整训练代码（Python API）

```python
# train_pavement.py
from ultralytics import YOLO

# 1. 加载预训练模型（推荐 yolov8m 或 yolov8l，因病害细节小）
model = YOLO('yolov8m.pt')  # 可选：yolov8s.pt / yolov8l.pt

# 2. 训练配置
results = model.train(
    data='pavement_dataset/dataset.yaml',
    epochs=150,
    imgsz=1280,              # 街景病害较小，建议高分辨率（640/1024/1280）
    batch=8,                 # 1280 分辨率下 batch=8（16GB GPU）
    name='pavement_yolov8m',
    project='runs/pavement_detection',
    device=0,
    cache=False,
    workers=8,
    patience=20,             # 20 轮无提升则早停
    exist_ok=True,
    verbose=True
)

print(f"✅ 训练完成！最佳模型路径: {results.save_dir}/weights/best.pt")
```

> 🔍 **训练建议**：
> - 使用 `imgsz=1280` 提升小目标（如细裂缝）检出率；
> - 若 GPU 显存不足，可设 `imgsz=640` + 启用 `mosaic=1.0` 增强；
> - 启用 `rect=True`（YOLOv8 默认开启）加速训练。

---

## 🔍 五、推理与可视化

### 单图推理

```python
# infer_pavement.py
from ultralytics import YOLO
import cv2

model = YOLO('runs/pavement_detection/pavement_yolov8m/weights/best.pt')
results = model('street_view_test.jpg', conf=0.25, iou=0.45)
annotated = results[0].plot()
cv2.imwrite('output.jpg', annotated)
print("检测结果已保存为 output.jpg")
```

### 视频流推理（车载/街景视频）

```python
cap = cv2.VideoCapture("street_video.mp4")
while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    results = model(frame, conf=0.3)
    annotated = results[0].plot()
    cv2.imshow("Pavement Defect Detection", annotated)
    if cv2.waitKey(1) == ord('q'): break
cap.release()
cv2.destroyAllWindows()
```

---

## 📊 六、模型评估（自动在训练后生成）

YOLOv8 会自动生成以下评估结果（位于 `runs/pavement_detection/pavement_yolov8m/`）：

- `val_batch0_pred.jpg`：预测 vs 真值对比图  
- `confusion_matrix.png`：混淆矩阵  
- `results.csv`：每轮 mAP、precision、recall  
- `F1_curve.png`、`PR_curve.png`：性能曲线  

也可手动评估：

```python
metrics = model.val(data='pavement_dataset/dataset.yaml')
print(f"mAP50: {metrics.box.map50:.3f}, mAP50-95: {metrics.box.map:.3f}")
```

---

## 🚀 七、部署：导出 ONNX 并推理

### 导出模型

```python
model.export(format='onnx', imgsz=1280, dynamic=True, simplify=True)
# 输出：best.onnx
```

### ONNX + OpenCV 推理（无需 PyTorch）

```python
# infer_onnx.py
import cv2
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("best.onnx")
input_name = session.get_inputs()[0].name

def preprocess(img, size=1280):
    h, w = img.shape[:2]
    scale = size / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (new_w, new_h))
    padded = np.full((size, size, 3), 114, dtype=np.uint8)
    padded[:new_h, :new_w] = resized
    input_tensor = padded.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return input_tensor, scale

img = cv2.imread("test.jpg")
input_tensor, scale = preprocess(img)
boxes, scores, classes = session.run(None, {input_name: input_tensor})
# 后处理略（需解析 YOLOv8 ONNX 输出格式）
```

> 更完整的 ONNX 后处理代码可提供，如有需要请告知。

---

## 🏗️ 八、系统应用场景

该系统可部署于：

- **道路巡检车**：实时检测病害并生成养护工单  
- **智慧城市平台**：接入街景数据库，定期评估路网健康度  
- **AI 辅助验收**：施工后自动比对修补区域完整性  
- **科研分析**：统计病害分布、类型、密度，支撑决策

---


