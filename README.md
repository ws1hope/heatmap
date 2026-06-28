# Grad-CAM Studio · 深度学习热力图可视化平台 (Gradio)

一个面向 **科研/教学** 的图像分类 CAM 可视化平台:一次上传图片,选好模型,**所有主流 CAM 方法**同屏出图,网格自带粗体方法名标题,一键导出 PNG,直接用于论文配图和汇报截图。

**接入的 13 种 CAM 方法** (来自 `grad-cam==1.5.5`): GradCAM、HiRes-CAM、GradCAM++、XGradCAM、EigenCAM、EigenGradCAM、LayerCAM、ScoreCAM、AblationCAM、FullGrad、ShapleyCAM、FinerCAM、RandomCAM(基线)。

> **关于 RefineCAM / SegEigenCAM**:这两个方法目前只存在于 `pytorch-grad-cam` 的 GitHub master 分支,尚未发布到 PyPI。后端注册表用 `try/except` 做了优雅降级 —— 一旦它们随下个 PyPI release 出现,UI 会自动列出,无需改代码。

## 项目结构

```
heatmap/
├── app.py                     ← 单文件 Gradio 入口 (python app.py)
├── requirements.txt
├── cam_engine/                ← CAM 计算引擎(13 方法注册表 + 统一执行器)
│   ├── registry.py
│   ├── runner.py
│   ├── reshape.py             ← ViT/Swin reshape_transform
│   ├── image_ops.py
│   ├── labels.py
│   └── __init__.py
├── models_registry/
│   ├── presets.py             ← 8 个预置模型 + target_layer 配方
│   ├── pytorch_loader.py
│   └── onnx_loader.py
├── samples/                   ← 测试用图
├── legacy/                    ← 早期 FastAPI + React + Docker 方案(留待容器化阶段使用)
└── README.md
```

## 快速开始

```bash
# 创建虚拟环境并安装依赖
cd /Users/wangsen/code/heatmap
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# 启动
.venv/bin/python app.py
```

浏览器打开 <http://127.0.0.1:7860>。

> 首次切换模型时 torchvision 会下载预训练权重(几十到几百 MB,只下一次)。GPU 用户无需改动 —— 代码自动 `torch.cuda.is_available()` 路由。

## 功能演示

### Tab 1 · 单方法

侧栏:上传图片 → 选模型 → 主面板选 CAM 方法 → 点 **生成热力图**。

得到:
- **叠加图**(原图 + 热力图,JET 颜色)
- **灰度热力图**(纯热力图,适合二次处理)
- **Top-5 预测**(目标类用 🎯 标记)

### Tab 2 · AI-CAM 总览

主面板:**多选**所有想看的 CAM 方法 → 调整 **布局与样式**(列数 / 子图尺寸 / 标题字号 / 标题颜色 / 是否带原图)→ 点 **生成 AI-CAM 总览**。

得到 **一张完整的 PNG**,所有方法以网格形式并排,每个子图带醒目方法名 + 耗时。**点图片右上角下载按钮即可保存。**

特色:
- **错误隔离**:某种方法跑挂(例如 ViT 上的某些 CAM 配置)不影响其他方法,失败子图显示红框错误信息。
- **CJK 字体自动识别**:启动时探测系统的 PingFang SC / Microsoft YaHei / Noto Sans CJK,中文标题不会变成方框。
- **DPI 120 + tight_layout**:导出的 PNG 论文级清晰度,无多余白边。
- **配置实时生效**:改列数/字号后再点"生成总览"即刻按新布局重新渲染。

## 接入的模型

| ID | 显示名 | 架构 | 默认 target_layer | reshape |
|---|---|---|---|---|
| `resnet18` | ResNet-18 (ImageNet) | resnet | `layer4.-1` | none |
| `resnet50` | ResNet-50 (ImageNet) | resnet | `layer4.-1` | none |
| `vit_b_16` | ViT-B/16 (ImageNet) | vit | `encoder.layers.-1.ln_1` | vit |
| `convnext_tiny` | ConvNeXt-Tiny (ImageNet) | convnext | `features.-1` | none |
| `swin_t` | Swin-T (ImageNet) | swin | `features.-1.-1.norm1` | swin |
| `efficientnet_b0` | EfficientNet-B0 | efficientnet | `features.-1` | none |
| `mobilenet_v3_large` | MobileNet-V3 Large | mobilenet | `features.-1` | none |
| `densenet121` | DenseNet-121 | densenet | `features.norm5` | none |

任何一个模型的默认 `target_layer` 都可以在侧栏 **Target Layer** 输入框里覆盖(支持 `path.with.-1` 形式的索引表达)。

## 后端单元测试

```bash
.venv/bin/pytest -q tests/   # 13 种 CAM × ResNet-18 全跑通
```

## 扩展点

- **加新 CAM 方法**:`cam_engine/registry.py` 加一行 `CamMethodSpec`,Gradio UI 自动出现。
- **加新模型**:`models_registry/presets.py` 的 `_PRESETS` 列表里加一项 + `target_layer_path` + `reshape_kind`。
- **跑通后容器化**:`legacy/` 里就是已经写好的 FastAPI + React + docker-compose 方案 —— 把 `cam_engine/`、`models_registry/` 软链或拷贝过去即可复用。

## 许可

代码:MIT。CAM 算法实现来自 `pytorch-grad-cam` (MIT) —— 学术使用请按对应论文引用。
