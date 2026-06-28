"""Grad-CAM Studio · Gradio single-file app.

Run: `python app.py`  →  open http://127.0.0.1:7860

Two tabs:
  1. 单方法 — pick one CAM method, see overlay + grayscale + Top-5 predictions.
  2. AI-CAM 总览 — pick multiple methods, render a matplotlib grid with method-
     name titles, adjustable columns / cell size / title font size, download
     the rendered figure as PNG.

The compute layer (`cam_engine/` + `models_registry/`) is the same code that
the FastAPI service in `legacy/` uses — all 13 CAM methods pass smoke tests
on ResNet-18, FullGrad/FinerCAM quirks are handled in cam_engine/runner.py.
"""

from __future__ import annotations

import io
import time
import traceback
from typing import Any

import gradio as gr
import matplotlib

matplotlib.use("Agg")  # headless renderer — must be set before pyplot import
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch
from PIL import Image


def _pick_cjk_font() -> str | None:
    """Return a matplotlib-known font that can render CJK glyphs, or None.

    matplotlib's default DejaVu Sans has no Han glyphs — any Chinese label in
    a subplot title prints empty boxes. We probe the system for common CJK
    families and fall back gracefully.
    """
    candidates = [
        "PingFang SC",       # macOS default
        "Heiti SC",
        "Hiragino Sans GB",
        "Songti SC",
        "Microsoft YaHei",   # Windows
        "SimHei",
        "Noto Sans CJK SC",  # Linux
        "Source Han Sans SC",
        "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return None


_CJK_FONT = _pick_cjk_font()
if _CJK_FONT:
    plt.rcParams["font.sans-serif"] = [_CJK_FONT, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    print(f"[grad-cam-studio] matplotlib CJK font = {_CJK_FONT}")
else:
    print("[grad-cam-studio] no CJK font found — Chinese labels in plots may render as boxes")

from cam_engine.image_ops import overlay_heatmap, pil_to_float01, to_input_tensor
from cam_engine.labels import label as imagenet_label
from cam_engine.registry import METHODS, list_methods
from cam_engine.reshape import get_reshape_transform
from cam_engine.runner import run_cam
from models_registry.presets import PRESETS, load_preset, resolve_layer

# ---------------------------------------------------------------------------
# Device & catalog helpers
# ---------------------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[grad-cam-studio] device = {DEVICE}")


def _method_choices() -> list[tuple[str, str]]:
    """Gradio Dropdown/CheckboxGroup expects (label, value) pairs."""
    out: list[tuple[str, str]] = []
    for m in list_methods():
        if m.is_meta or m.key == "segeigencam":
            continue
        out.append((m.display_name, m.key))
    return out


def _model_choices() -> list[tuple[str, str]]:
    return [(p.display_name, p.id) for p in PRESETS.values()]


def _default_methods() -> list[str]:
    """Sensible default selection for the overview tab."""
    return [
        k
        for k, m in METHODS.items()
        if not m.is_meta and k not in {"segeigencam", "randomcam"}
    ]


# ---------------------------------------------------------------------------
# Single-method tab
# ---------------------------------------------------------------------------


def run_single(
    image_pil: Image.Image | None,
    model_id: str,
    method_key: str,
    target_class_text: str,
    target_layer_text: str,
    image_weight: float,
) -> tuple[Any, Any, list[list[Any]], str]:
    """Compute one CAM. Returns (overlay PIL, grayscale PIL, top5 table rows, status md)."""
    if image_pil is None:
        return None, None, [], "**请先上传图片。**"

    preset = PRESETS[model_id]
    model = load_preset(model_id, DEVICE)
    rgb01 = pil_to_float01(image_pil, preset.input_size)
    x = to_input_tensor(rgb01, DEVICE)

    with torch.no_grad():
        logits = model(x)
    probs = torch.softmax(logits, dim=-1)[0]
    argmax = int(torch.argmax(logits, dim=-1)[0].item())
    target_class = _parse_int(target_class_text, default=argmax)

    layer_path = (target_layer_text or "").strip() or preset.target_layer_path
    target_layers = [resolve_layer(model, layer_path)]
    reshape = get_reshape_transform(preset.reshape_kind, preset.input_size)

    t0 = time.perf_counter()
    grayscale = run_cam(
        method_key=method_key,
        model=model,
        input_tensor=x,
        target_class=target_class,
        target_layers=target_layers,
        reshape_transform=reshape,
    )
    dt_ms = int((time.perf_counter() - t0) * 1000)

    overlay = overlay_heatmap(rgb01, grayscale, image_weight=image_weight)
    overlay_img = Image.fromarray(overlay)
    heat_img = Image.fromarray((np.clip(grayscale, 0.0, 1.0) * 255).astype(np.uint8))

    # Top-5 table — values must be JSON-serializable plain types for gr.Dataframe.
    topk = torch.topk(probs, k=5)
    rows: list[list[Any]] = []
    for i, (s, idx) in enumerate(zip(topk.values.tolist(), topk.indices.tolist()), 1):
        marker = "🎯" if int(idx) == target_class else ""
        rows.append([i, marker, int(idx), imagenet_label(int(idx)), f"{s * 100:.2f}%"])

    spec = METHODS[method_key]
    status = (
        f"**{spec.display_name}** · 目标类 `#{target_class}` "
        f"({imagenet_label(target_class)}) · {dt_ms} ms · 设备 `{DEVICE.type}`"
    )
    return overlay_img, heat_img, rows, status


def _parse_int(text: str, default: int) -> int:
    text = (text or "").strip()
    if not text:
        return default
    try:
        return int(text)
    except ValueError:
        return default


# ---------------------------------------------------------------------------
# AI-CAM overview tab
# ---------------------------------------------------------------------------


def run_overview(
    image_pil: Image.Image | None,
    model_id: str,
    method_keys: list[str],
    target_class_text: str,
    target_layer_text: str,
    image_weight: float,
    columns: int,
    cell_inches: float,
    title_fontsize: int,
    title_color: str,
    show_orig: bool,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
) -> tuple[Image.Image | None, str]:
    """Compute all chosen methods, render a tight matplotlib grid, return PIL + status."""
    if image_pil is None:
        return None, "**请先上传图片。**"
    if not method_keys:
        return None, "**请至少勾选一种 CAM 方法。**"

    preset = PRESETS[model_id]
    model = load_preset(model_id, DEVICE)
    rgb01 = pil_to_float01(image_pil, preset.input_size)
    x = to_input_tensor(rgb01, DEVICE)

    with torch.no_grad():
        logits = model(x)
    argmax = int(torch.argmax(logits, dim=-1)[0].item())
    target_class = _parse_int(target_class_text, default=argmax)

    layer_path = (target_layer_text or "").strip() or preset.target_layer_path
    target_layers = [resolve_layer(model, layer_path)]
    reshape = get_reshape_transform(preset.reshape_kind, preset.input_size)

    # Compute every method, collecting (display_name, overlay_uint8, error_or_None, time_ms).
    cells: list[tuple[str, np.ndarray | None, str | None, int]] = []
    if show_orig:
        cells.append(("原图", (rgb01 * 255).astype(np.uint8), None, 0))

    total = len(method_keys)
    for i, key in enumerate(method_keys):
        progress((i + 1) / (total + 1), desc=f"计算 {key} …")
        spec = METHODS.get(key)
        if spec is None:
            cells.append((key, None, f"unknown method: {key}", 0))
            continue
        t0 = time.perf_counter()
        try:
            gray = run_cam(
                method_key=key,
                model=model,
                input_tensor=x,
                target_class=target_class,
                target_layers=target_layers,
                reshape_transform=reshape,
            )
            overlay = overlay_heatmap(rgb01, gray, image_weight=image_weight)
            cells.append((spec.display_name, overlay, None, int((time.perf_counter() - t0) * 1000)))
        except Exception as exc:
            traceback.print_exc()
            cells.append(
                (spec.display_name, None, f"{type(exc).__name__}: {exc}", int((time.perf_counter() - t0) * 1000))
            )

    progress(1.0, desc="渲染图表 …")
    fig_img = _render_grid(
        cells,
        columns=max(1, int(columns)),
        cell_inches=float(cell_inches),
        title_fontsize=int(title_fontsize),
        title_color=title_color,
    )

    label = imagenet_label(target_class)
    ok = sum(1 for _, ov, err, _ in cells if ov is not None and err is None)
    err = sum(1 for _, _, e, _ in cells if e)
    timing = ", ".join(f"{n}: {t} ms" for n, ov, e, t in cells if ov is not None and e is None)
    status = (
        f"**AI-CAM Overview** · 目标类 `#{target_class}` ({label}) · "
        f"成功 {ok} · 失败 {err} · 设备 `{DEVICE.type}`\n\n_耗时:_ {timing}"
    )
    return fig_img, status


def _render_grid(
    cells: list[tuple[str, np.ndarray | None, str | None, int]],
    columns: int,
    cell_inches: float,
    title_fontsize: int,
    title_color: str,
) -> Image.Image:
    """Render the overview as one tight matplotlib figure and return a PIL Image."""
    n = len(cells)
    cols = max(1, min(columns, n))
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(cols * cell_inches, rows * (cell_inches + 0.35)),
        squeeze=False,
        dpi=120,
    )
    for idx in range(rows * cols):
        r, c = divmod(idx, cols)
        ax = axes[r][c]
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_frame_on(False)
        if idx >= n:
            ax.set_visible(False)
            continue
        title, img, err, ms = cells[idx]
        if img is not None:
            ax.imshow(img)
        else:
            # Render an error placeholder so the grid stays aligned.
            ax.imshow(np.full((10, 10, 3), 250, dtype=np.uint8))
            ax.text(
                0.5,
                0.5,
                f"Error\n{err}",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=max(8, title_fontsize - 4),
                color="#b91c1c",
                wrap=True,
            )
        subtitle = title if ms == 0 else f"{title}  ·  {ms} ms"
        ax.set_title(
            subtitle,
            fontsize=title_fontsize,
            color=title_color,
            fontweight="bold",
            pad=6,
        )

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

CSS = """
.gradio-container { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; }
footer { display: none !important; }
"""


def build_ui() -> gr.Blocks:
    method_choices = _method_choices()
    model_choices = _model_choices()

    with gr.Blocks(title="Grad-CAM Studio") as demo:
        gr.Markdown("# 🔥 Grad-CAM Studio\n_13 种 CAM 方法 · AI-CAM 一键总览 · 一份代码本地跑_")

        with gr.Row():
            with gr.Column(scale=1, min_width=280):
                gr.Markdown("### 🖼 输入")
                image_in = gr.Image(type="pil", label="图片", height=260)

                gr.Markdown("### 🧠 模型")
                model_dd = gr.Dropdown(
                    choices=model_choices,
                    value=model_choices[0][1] if model_choices else None,
                    label="预置模型",
                    interactive=True,
                )

                gr.Markdown("### 🎯 目标")
                target_class_in = gr.Textbox(
                    label="目标类别索引",
                    placeholder="留空 = 用模型预测的 Top-1",
                    value="",
                )
                target_layer_in = gr.Textbox(
                    label="Target Layer (可选覆盖)",
                    placeholder="留空 = 使用模型推荐层",
                    value="",
                )
                image_weight_in = gr.Slider(
                    minimum=0.0, maximum=1.0, value=0.5, step=0.05, label="叠加权重(原图 ↔ 热力图)"
                )

            with gr.Column(scale=3):
                with gr.Tabs():
                    # -------- Tab 1: single method --------
                    with gr.Tab("单方法"):
                        method_dd = gr.Dropdown(
                            choices=method_choices,
                            value=method_choices[0][1] if method_choices else None,
                            label="CAM 方法",
                            interactive=True,
                        )
                        run_btn_single = gr.Button("🚀 生成热力图", variant="primary")
                        status_single = gr.Markdown("")
                        with gr.Row():
                            overlay_out = gr.Image(label="叠加图", height=320)
                            heat_out = gr.Image(label="灰度热力图", height=320)
                        top5_out = gr.Dataframe(
                            headers=["#", "🎯", "类索引", "类别", "概率"],
                            datatype=["number", "str", "number", "str", "str"],
                            label="Top-5 预测",
                            row_count=(5, "fixed"),
                            interactive=False,
                        )

                    # -------- Tab 2: AI-CAM overview --------
                    with gr.Tab("AI-CAM 总览"):
                        methods_in = gr.CheckboxGroup(
                            choices=method_choices,
                            value=_default_methods(),
                            label="选择要并排显示的 CAM 方法",
                        )
                        with gr.Row():
                            select_all_btn = gr.Button("全选", size="sm")
                            select_grad_free_btn = gr.Button("仅梯度无关方法", size="sm")
                            clear_btn = gr.Button("清空", size="sm")
                        with gr.Accordion("布局与样式", open=True):
                            with gr.Row():
                                columns_in = gr.Slider(
                                    minimum=1, maximum=8, value=4, step=1, label="列数"
                                )
                                cell_size_in = gr.Slider(
                                    minimum=1.5,
                                    maximum=6.0,
                                    value=3.0,
                                    step=0.5,
                                    label="子图尺寸 (英寸)",
                                )
                            with gr.Row():
                                title_fs_in = gr.Slider(
                                    minimum=8, maximum=28, value=14, step=1, label="标题字号"
                                )
                                title_color_in = gr.ColorPicker(value="#1f2328", label="标题颜色")
                                show_orig_in = gr.Checkbox(
                                    value=True, label="同时显示原图作为参考"
                                )
                        run_btn_ov = gr.Button("🎨 生成 AI-CAM 总览", variant="primary")
                        status_ov = gr.Markdown("")
                        overview_out = gr.Image(
                            label="AI-CAM 总览 (右上角按钮可下载 PNG)",
                            type="pil",
                            height=720,
                        )

        # ---- Event wiring ----
        run_btn_single.click(
            fn=run_single,
            inputs=[
                image_in,
                model_dd,
                method_dd,
                target_class_in,
                target_layer_in,
                image_weight_in,
            ],
            outputs=[overlay_out, heat_out, top5_out, status_single],
        )

        run_btn_ov.click(
            fn=run_overview,
            inputs=[
                image_in,
                model_dd,
                methods_in,
                target_class_in,
                target_layer_in,
                image_weight_in,
                columns_in,
                cell_size_in,
                title_fs_in,
                title_color_in,
                show_orig_in,
            ],
            outputs=[overview_out, status_ov],
        )

        # CheckboxGroup quick-select buttons.
        all_keys = [v for _, v in method_choices]
        grad_free_keys = [
            v for _, v in method_choices if not METHODS[v].requires_grad
        ]
        select_all_btn.click(lambda: gr.update(value=all_keys), outputs=methods_in)
        select_grad_free_btn.click(
            lambda: gr.update(value=grad_free_keys), outputs=methods_in
        )
        clear_btn.click(lambda: gr.update(value=[]), outputs=methods_in)

        # When the user changes models, refresh the Target Layer placeholder.
        def _on_model_change(model_id: str) -> dict:
            p = PRESETS[model_id]
            return gr.update(placeholder=f"默认: {p.target_layer_path}", value="")

        model_dd.change(_on_model_change, inputs=model_dd, outputs=target_layer_in)

    return demo


if __name__ == "__main__":
    ui = build_ui()
    # share=False keeps it on localhost; set GRADIO_SERVER_NAME=0.0.0.0 if you want LAN access.
    ui.launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True,
        css=CSS,
        theme=gr.themes.Soft(),
    )
