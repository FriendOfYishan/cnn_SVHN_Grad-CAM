# CNN 街景门牌号数字识别项目

本项目基于 PyTorch 实现 SVHN 街景门牌号数字识别，包含数据预处理、CNN 训练、测试评估、Grad-CAM 可解释性可视化和 tkinter 图形界面。

## 当前数据目录

你已将 SVHN 数据放在：

```text
data/raw/train/train/*.png
data/raw/train/train/digitStruct.mat
data/raw/test/test/*.png
data/raw/test/test/digitStruct.mat
```

`prepare_svhn.py` 会自动识别这种目录结构，并根据 `digitStruct.mat` 裁剪单个数字图片，输出到 ImageFolder 格式：

```text
data/processed/train/0..9/
data/processed/val/0..9/
data/processed/test/0..9/
```

## 安装依赖

建议先创建虚拟环境，然后安装依赖：

```powershell
pip install -r requirements.txt
```

## 使用流程

1. 预处理数据：

```powershell
python -m src.prepare_svhn --config configs/default.yaml
```

如果要重新生成裁剪结果：

```powershell
python -m src.prepare_svhn --config configs/default.yaml --force
```

2. 训练模型：

```powershell
python -m src.train --config configs/default.yaml
```

最佳模型会保存到：

```text
outputs/models/best_cnn.pth
```

3. 测试评估：

```powershell
python -m src.evaluate --config configs/default.yaml
```

评估结果会输出到：

```text
outputs/logs/evaluation_metrics.json
outputs/logs/classification_report.txt
outputs/figures/confusion_matrix.png
```

4. 生成 Grad-CAM 可解释性图片：

```powershell
python -m src.explain_gradcam --config configs/default.yaml
```

结果会保存到：

```text
outputs/figures/gradcam_digit_*.png
outputs/figures/gradcam_examples.png
```

5. 启动 GUI：

```powershell
python -m src.gui_app --config configs/default.yaml
```

GUI 可选择本地图片并识别完整门牌号，也内置示例图片下拉框，可直接点击“加载示例并识别”演示从选图到输出结果的流程，并可生成 Grad-CAM 热力图。

## 项目结构

```text
configs/default.yaml        训练和数据配置
data/raw/                   原始 SVHN 数据
data/processed/             裁剪后的 ImageFolder 数据
src/download_data.py        可选数据下载脚本
src/prepare_svhn.py         解析 digitStruct.mat 并裁剪数字
src/dataset.py              Dataset 和 DataLoader
src/model.py                SimpleCNN 模型
src/train.py                训练与验证
src/evaluate.py             测试集评估
src/explain_gradcam.py      Grad-CAM 可解释性
src/gui_app.py              tkinter GUI
src/utils.py                通用工具
outputs/                    模型、日志和图表输出
report/                     报告材料
appendix/                   附录材料
```
