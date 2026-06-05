# 图像目标检测框架

基于 PyTorch + YOLOv8 的目标检测全流程框架。包含训练管线、Web API 部署、模型+数据快照回溯系统。设计为配置驱动、模块化，为将来升级为 AutoML 元模型打好基础。

**硬件要求**：NVIDIA GPU（≥6GB 显存）用于训练，CPU 即可推理。

---

## 目录

- [快速开始](#快速开始)
- [环境搭建](#环境搭建)
- [准备数据集](#准备数据集)
  - [第一步：收集图片](#第一步收集图片)
  - [第二步：标注图片](#第二步标注图片)
  - [第三步：放入框架](#第三步放入框架)
  - [第四步：配置类别](#第四步配置类别)
- [训练模型](#训练模型)
- [模型推理](#模型推理)
- [Web API 部署](#web-api-部署)
- [快照系统](#快照系统)
- [项目结构说明](#项目结构说明)
- [扩展方向](#扩展方向通往-automl)
- [常见问题](#常见问题)

---

## 快速开始

```powershell
# 1. 进入项目目录
cd image-detection-framework

# 2. 激活虚拟环境（已创建好，依赖已安装）
.venv\Scripts\Activate.ps1

# 如果上面的命令报错（PowerShell 执行策略限制），用这个替代：
.venv\Scripts\python.exe -m pip list  # 验证环境可用

# 3. 准备数据集（收集图片 + 标注）

# 4. 双击 auto_convert.bat（自动转格式+配类别）

# 5. 开始训练（类别已自动配置）
.venv\Scripts\python.exe scripts/train.py

# 6. 启动 API 服务（训练完成后）
.venv\Scripts\python.exe -m api.app --model outputs/runs/detect/train/weights/best.pt
```

然后访问 http://localhost:8000/docs 查看 Swagger API 文档并测试。

---

## 环境搭建

当前项目已创建好虚拟环境 `.venv`，所有依赖已安装完毕。以下是环境详情：

| 组件 | 版本 | 说明 |
|------|------|------|
| Python | 3.13.13 | 系统全局安装 |
| PyTorch | 2.6.0+cu124 | CUDA 12.4 版本，支持 GPU 训练 |
| ultralytics | 8.4.60 | YOLOv8 核心库 |
| FastAPI | 0.136.3 | Web API 框架 |
| 虚拟环境 | `.venv/` | 项目隔离环境 |

**为什么选择 venv 而不是 Conda？**
- PyTorch 的 pip 包已内置 CUDA 依赖，不需要 Conda 来管理 CUDA toolkit
- venv 体积小（几十 MB vs Conda 的 3GB+），迁移和部署更简单
- 部署到别人电脑时，对方也只需 `python -m venv .venv`，轻量级

**环境验证：**

```powershell
# 检查 GPU 是否可用
.venv\Scripts\python.exe -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"
# 应输出:
# CUDA: True
# GPU: NVIDIA GeForce RTX 4060 Laptop GPU

# 检查 ultralytics
.venv\Scripts\python.exe -c "from ultralytics import YOLO; print('OK')"
```

**如果要在其他电脑上重建环境：**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 准备数据集

目标检测需要两类文件：**图片** + **标注文件**（每张图片对应一个同名 .txt 文件，记录框的位置和类别）。

整个流程分四步。

### 第一步：收集图片

- 每类目标至少准备 **100 张**图片，越多效果越好
- 图片来源：手机拍摄、网络下载、公开数据集均可
- 支持的格式：`.jpg` `.jpeg` `.png` `.bmp`
- 按照大约 **8:2** 的比例分成训练集和验证集
- 图片尺寸建议不超过 1920×1080，太大可以事后统一缩放

### 第二步：标注图片

推荐使用 **LabelImg**，一款免费、轻量的桌面标注工具，生成的文件与本框架直接兼容。

```powershell
# 安装（在虚拟环境中）
.venv\Scripts\python.exe -m pip install labelImg

# 启动
.venv\Scripts\python.exe -m labelImg
```

**标注工具**：推荐使用 **labelme**（已内置在 `requirements.txt` 中，运行 `setup.bat` 自动安装）。

启动：
```powershell
.venv\Scripts\python.exe -m labelme
```

**labelme 操作步骤：**

1. 点击左侧 `Open Dir` → 选择 `data/datasets/custom/images/train/`
2. 点击左侧 `Change Save Dir` → 选择 `data/datasets/custom/labels/train/`
3. 在左侧菜单栏确认格式为 **YOLO**
4. 按键盘 `W` → 鼠标拖拽创建矩形框 → 框住目标 → 输入类别名称（如 `cat`）
5. 按 `Ctrl+S` 保存
6. 按 `D` 切换到下一张图片，重复步骤 4-5
7. 所有训练图片标注完后，对验证集重复以上操作（路径换成 `val`）

**生成的标注文件格式：**
每张图片对应一个同名 `.txt` 文件，每行代表一个检测框：
```
0 0.523 0.456 0.234 0.189
```
含义：`class_id center_x center_y width height`（全部是归一化值，范围 0~1）

**其他标注工具：**

| 工具 | 特点 | 链接 |
|------|------|------|
| LabelImg | 本地桌面工具，简单快速，推荐新手使用 | `pip install labelImg` |
| Roboflow | 在线平台，有数据增强、版本管理，免费额度够用 | https://roboflow.com |
| CVAT | 适合大量数据、团队协作 | https://cvat.ai |

### 自动转换（替代手动第三步）

标注完成后，**双击 `auto_convert.bat`** 即可自动完成：
- JSON → YOLO `.txt` 格式
- 按 8:2 拆分训练集/验证集
- 移动图片到对应目录
- 自动更新 `dataset.yaml` 和 `configs/default.yaml` 中的类别配置

无需手动编辑任何配置文件。

### 第三步：放入框架（已由 auto_convert.bat 自动完成）


标注完成后，确保目录结构如下：

```
data/datasets/custom/
├── images/
│   ├── train/          ← 80% 训练图片放这里
│   │   ├── img001.jpg
│   │   ├── img002.jpg
│   │   └── ...
│   └── val/            ← 20% 验证图片放这里
│       ├── img101.jpg
│       └── ...
├── labels/
│   ├── train/          ← 与 train 图片一一对应的 .txt 标注
│   │   ├── img001.txt
│   │   ├── img002.txt
│   │   └── ...
│   └── val/            ← 与 val 图片一一对应的 .txt 标注
│       ├── img101.txt
│       └── ...
└── dataset.yaml
```

**校验数据完整性**（强烈建议在训练前运行）：

```powershell
.venv\Scripts\python.exe scripts/train.py --dry-run
```

会自动检查：图片和标注是否一一对应、类别定义是否一致、目录结构是否完整。

### 第四步：配置类别

编辑两个文件，填入你的类别信息。

**文件一：`data/datasets/custom/dataset.yaml`**

```yaml
nc: 2                # 类别数量
names: [cat, dog]    # 类别名称列表
```

**文件二：`configs/default.yaml`** 中的 `data.classes` 字段：

```yaml
data:
  classes: [cat, dog]
```

两个地方的类别名称必须一致。

---

## 训练模型

### 基础训练

```powershell
# 使用默认配置开始训练
.venv\Scripts\python.exe scripts/train.py

# 指定 GPU
.venv\Scripts\python.exe scripts/train.py --device 0

# 覆盖超参数
.venv\Scripts\python.exe scripts/train.py --epochs 200 --batch 8 --lr 0.0005
```

### 核心参数说明

| 参数 | 位置 | 含义 | 建议值 |
|------|------|------|--------|
| `model.name` | config → model | 预训练模型尺寸 | `yolov8n`(最快) → `yolov8s` → `yolov8m`(最准) |
| `training.epochs` | config → training | 训练轮数 | 简单任务 50~100，复杂任务 200~300 |
| `training.batch` | config → training | 每批图片数量 | 8GB 显存建议 8~16，显存不足则减半 |
| `training.imgsz` | config → training | 输入图片尺寸 | 默认 640，小目标检测可加大到 1280 |
| `training.lr0` | config → training | 初始学习率 | 默认 0.001，收敛慢可加大到 0.01 |
| `training.patience` | config → training | 早停耐心值 | 验证集连续 N 轮不提升则自动停止 |

### 训练产物

训练完成后在 `outputs/runs/detect/train/` 目录下会生成：

| 文件 | 说明 |
|------|------|
| `weights/best.pt` | **验证集上表现最好的模型**——部署用这个 |
| `weights/last.pt` | 最后一轮的模型——可用来继续训练 |
| `results.csv` | 每轮训练的详细指标数据 |
| `results.png` | 损失曲线和精度曲线图 |
| `confusion_matrix.png` | 混淆矩阵图 |

### 如何判断模型训练得好不好

打开 `outputs/runs/detect/train/results.png`，关注以下指标：

| 指标 | 含义 | 好的标准 |
|------|------|----------|
| **mAP50** | IoU=0.5 时的平均精度 | > 0.7 基本可用，> 0.9 非常好 |
| **mAP50-95** | 更严格的多 IoU 平均精度 | > 0.5 说明模型较准确 |
| **Precision** | 检测到的目标中有多少是对的 | 越高越好 |
| **Recall** | 真实目标中有多少被检测到了 | 越高越好 |

> 如果 mAP50 一直很低（< 0.3），可能的原因：标注质量差、数据量太少、类别太难区分、模型太小。

---

## 模型推理

### 命令行推理

```powershell
# 单张图片检测
.venv\Scripts\python.exe scripts/detect.py --model outputs/runs/detect/train/weights/best.pt --image test.jpg

# 绘制检测框并保存结果图
.venv\Scripts\python.exe scripts/detect.py --model best.pt --image test.jpg --draw --output result.jpg

# 批量检测一个目录下的所有图片
.venv\Scripts\python.exe scripts/detect.py --model best.pt --dir ./test_images/

# 以 JSON 格式输出
.venv\Scripts\python.exe scripts/detect.py --model best.pt --image test.jpg --json
```

### Python 代码调用

```python
from src.detector import Detector

detector = Detector("outputs/runs/detect/train/weights/best.pt")
results = detector.detect("cat.jpg")

for r in results:
    print(f"{r['class']}: {r['confidence']} @ {r['bbox']}")

# 输出示例:
# cat: 0.9234 @ [120.5, 45.2, 380.0, 420.1]
# dog: 0.8765 @ [450.3, 100.1, 780.9, 500.3]
```

---

## Web API 部署

训练好的模型可以部署为 HTTP API 服务，部署到别人电脑上使用。

### 直接启动

```powershell
# 指定模型文件启动
.venv\Scripts\python.exe -m api.app --model outputs/runs/detect/train/weights/best.pt --port 8000
```

然后打开浏览器访问 http://localhost:8000/docs，在 Swagger UI 中可以直接上传图片测试。

**终端 curl 测试：**

```powershell
curl -X POST -F "file=@test.jpg" http://localhost:8000/detect
```

**响应示例：**

```json
{
  "success": true,
  "detections": [
    {
      "class": "cat",
      "class_id": 0,
      "confidence": 0.9234,
      "bbox": [120.5, 45.2, 380.0, 420.1]
    }
  ],
  "count": 1,
  "image_size": [640, 480]
}
```

### API 端点一览

| 端点 | 方法 | 功能 |
|------|------|------|
| `/detect` | POST | 上传图片进行目标检测 |
| `/health` | GET | 服务健康检查，查看模型状态 |
| `/snapshots` | GET | 列出所有快照 |
| `/snapshots` | POST | 手动创建快照 |
| `/snapshots/{id}/restore` | POST | 从指定快照恢复模型 |

### Docker 部署

如果对方电脑不想装 Python，可以用 Docker 一键部署：

```powershell
# 构建镜像
docker build -t detect-api -f docker/Dockerfile .

# 启动容器（CPU 推理即可）
docker run -p 8000:8000 -v ${PWD}/outputs:/app/outputs detect-api
```

也可以用 docker-compose：

```powershell
cd docker
docker compose up -d
```

---

## 快照系统

快照系统用于保存重要训练状态，可以在任何时候回溯到之前的模型和配置。

### 自动快照

每次运行 `python scripts/train.py` 训练完成后，框架会自动创建一次快照，记录：

- 训练出的 `best.pt` 模型权重
- 训练时使用的配置文件
- 训练指标（mAP、loss 等）
- 当前 Git commit 哈希（方便定位代码版本）

快照保存在 `snapshots/` 目录下，按时间戳命名。

### 手动管理

```powershell
# 列出所有快照
.venv\Scripts\python.exe scripts/snapshot.py list

# 手动创建一个快照
.venv\Scripts\python.exe scripts/snapshot.py save `
    --model outputs/runs/detect/train/weights/best.pt `
    --config configs/default.yaml `
    --label "v2-增加了200张图片"

# 从快照恢复模型
.venv\Scripts\python.exe scripts/snapshot.py restore `
    --id 20250604_215000 `
    --output models/restored.pt
```

### DVC 数据版本管理（进阶）

快照不会复制图片本身（避免占用大量磁盘空间）。数据集的版本管理用 DVC：

```powershell
# 初始化 DVC
dvc init

# 跟踪数据集
dvc add data/datasets/custom/

# 推送到本地存储（后续可改为 S3/GCS 云存储）
dvc remote add -d myremote ./dvc-remote/
dvc push
```

---

## 项目结构说明

```
image-detection-framework/
│
├── configs/default.yaml          ← 训练参数集中管理（改这一个文件即可）
├── data/datasets/custom/         ← 数据集（图片 + 标注）
├── src/                          ← 核心 Python 模块
│   ├── trainer.py                ← 训练管理器
│   ├── detector.py               ← 推理引擎
│   ├── snapshot.py               ← 快照系统
│   └── config.py                 ← 配置加载与校验
├── scripts/                      ← 命令行入口
│   ├── train.py                  ← 训练启动脚本
│   ├── detect.py                 ← 推理脚本
│   └── snapshot.py               ← 快照管理脚本
├── api/                          ← Web API 服务
│   ├── app.py                    ← 主入口
│   ├── routes.py                 ← 路由定义
│   └── schemas.py                ← 数据模型
├── tests/                        ← 单元测试（当前 20 个用例全部通过）
├── snapshots/                    ← 快照存储目录
├── outputs/                      ← 训练产物（不入 Git）
├── docker/                       ← Docker 部署文件
└── README.md                     ← 本文件
```

### 模块间关系

```
configs/default.yaml
       │
       ▼
  config.py (加载/校验) ──► trainer.py (训练) ──► snapshot.py (自动快照)
                                   │
                                   ▼
                            outputs/best.pt
                                   │
                    ┌──────────────┼──────────────┐
                    ▼              ▼              ▼
              detector.py    scripts/detect.py   api/app.py
              (Python API)   (命令行推理)       (Web API)
```

---

## 扩展方向（通往 AutoML）

当前框架已为将来的 AutoML 元模型预留了扩展接口。

### 短期目标（掌握基础后）

1. **多配置对比实验**：在 `configs/` 下创建多份 YAML 配置，批量训练对比不同参数的效果
2. **模型导出加速**：`yolo export format=onnx` 将模型导出为 ONNX 格式，推理速度提升 2-3 倍
3. **数据自动增强**：用 `albumentations` 库自动扩充数据集，减少人工收集图片的压力
4. **实验可视化**：接入 TensorBoard 或 MLflow 追踪训练过程

### 中期目标

5. **超参数自动搜索**：编写脚本自动遍历 epoch/batch/lr 组合，自动记录结果到快照系统
6. **模型尺寸自动选择**：根据数据集规模自动推荐 yolov8n/s/m/l/x
7. **增量训练**：在新数据上用 `last.pt` 作为起点继续训练，不必从头开始

### 长期目标（元模型）

8. **训练编排器**：一个调度程序，接收"数据集路径 + 需求描述"，自动生成配置、启动训练、评估结果、选出最优模型
9. **神经网络架构搜索 (NAS)**：自动探索不同的 backbone/neck/head 组合
10. **自监督预训练**：利用无标注数据预训练，大幅减少人工标注成本

**元模型架构预想：**

```
用户 → [上传图片+标注] → 数据集分析 → 配置生成 → 并行训练N组 → 自动评估 → 选出最优模型 → API自动部署
                         ↑                                                      │
                         └──────── 反馈优化 ←── 元模型 ←──────────────────────┘
```

---

## 常见问题

**Q: 训练时显存不足（CUDA out of memory）怎么办？**
A: 三个方法，按优先级尝试：
1. 减小 `training.batch`（如 16 → 8 → 4）
2. 减小 `training.imgsz`（如 640 → 416 → 320）
3. 换用更小的模型 `yolov8n` 替代 `yolov8s`

**Q: 训练非常慢？**
A: 先确认 GPU 是否在工作：
```powershell
.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```
如果输出 `False`，说明 PyTorch 装的是 CPU 版本。需要重新安装 CUDA 版本的 PyTorch。

**Q: 部署到别人电脑上需要对方装什么？**
A: 两种方式：
- Docker 方式：对方只需安装 Docker，一键启动
- 直接方式：对方需要 Python 3.11+ → `pip install -r requirements.txt` → 启动 API

**Q: 标注图片工作量太大怎么办？**
A: 建议先用少量数据（每类 50 张）跑通整个流程，确认没问题后再投入时间大规模标注。也可以先用 COCO 等公开数据集练手。

**Q: 训练好的模型能用在其他项目里吗？**
A: 可以。`best.pt` 是标准的 ultralytics 格式，只要对方装了 `ultralytics` 就能直接用，不依赖本框架。

**Q: mAP 一直很低怎么办？**
A: 排查清单：
1. 检查标注质量——框是否准确、类别是否正确
2. 增加数据量——每类至少 100 张，更多更好
3. 增大模型——从 `yolov8n` 换到 `yolov8s` 或 `yolov8m`
4. 增加训练轮数——从 100 提升到 200~300
5. 检查数据增强参数——适当加大 `mosaic` 和 `scale`