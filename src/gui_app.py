from __future__ import annotations

import argparse
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageTk

from src.dataset import single_image_tensor
from src.explain_gradcam import GradCAM, overlay_heatmap
from src.model import load_model_from_checkpoint
from src.sequence_dataset import (
    build_or_load_sequence_records,
    crop_single_digit_region,
    preprocess_sequence_image,
)
from src.sequence_model import decode_sequence, load_sequence_model_from_checkpoint
from src.utils import get_device, load_config


class DigitRecognizerApp:
    def __init__(self, root: tk.Tk, config: dict, model_path: str | None = None):
        self.root = root
        self.config = config
        self.device = get_device()
        self.image_path: Path | None = None
        self.original_image: Image.Image | None = None
        self.preview_image = None
        self.gradcam_image = None

        self.model = None
        self.sequence_model = None
        self.annotation_index = {}
        self.example_options: dict[str, Path] = {}
        sequence_path = Path(model_path or config["paths"].get("sequence_model_path", "outputs/models/best_sequence_cnn.pth"))
        single_path = Path(config["paths"]["model_path"])

        if single_path.exists():
            self.model, _checkpoint = load_model_from_checkpoint(single_path, device=self.device)
        if sequence_path.exists():
            self.sequence_model, _checkpoint = load_sequence_model_from_checkpoint(sequence_path, device=self.device)
        if self.model is None and self.sequence_model is None:
            raise FileNotFoundError(f"Model checkpoint not found: {sequence_path} or {single_path}")
        if self.model is not None:
            try:
                records = build_or_load_sequence_records(config)
                for split_records in records.values():
                    for record in split_records:
                        self.annotation_index[str(Path(record.image_path).resolve()).lower()] = record
                self.example_options = self._build_example_options(records)
                self.mode = "bbox"
            except Exception:
                self.mode = "single"
        else:
            self.mode = "sequence"

        self.root.title("SVHN CNN House Number Recognizer")
        self.root.geometry("760x640")
        self.root.minsize(680, 560)
        self._build_ui()

    def _build_ui(self) -> None:
        toolbar = tk.Frame(self.root, padx=10, pady=10)
        toolbar.pack(fill=tk.X)

        tk.Button(toolbar, text="选择图片", command=self.choose_image, width=12).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(toolbar, text="识别", command=self.predict, width=12).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(toolbar, text="生成 Grad-CAM", command=self.show_gradcam, width=16).pack(side=tk.LEFT)

        example_bar = tk.Frame(self.root, padx=10, pady=(0, 8))
        example_bar.pack(fill=tk.X)
        tk.Label(example_bar, text="示例图片：").pack(side=tk.LEFT)
        if self.example_options:
            first_example = next(iter(self.example_options))
            self.example_var = tk.StringVar(value=first_example)
            tk.OptionMenu(example_bar, self.example_var, *self.example_options.keys()).pack(side=tk.LEFT, padx=(4, 8))
            tk.Button(example_bar, text="加载示例并识别", command=self.load_selected_example, width=16).pack(side=tk.LEFT)
        else:
            self.example_var = tk.StringVar(value="")
            tk.Label(example_bar, text="未找到可用 SVHN 示例；可点击“选择图片”手动导入。").pack(side=tk.LEFT, padx=(4, 0))

        hint = tk.Label(
            self.root,
            text="操作说明：点击“选择图片”导入图片，或加载内置示例，然后点击“识别”输出完整门牌号。",
            anchor=tk.W,
            padx=12,
        )
        hint.pack(fill=tk.X)

        content = tk.Frame(self.root, padx=10, pady=8)
        content.pack(fill=tk.BOTH, expand=True)

        left = tk.Frame(content)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        right = tk.Frame(content)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        tk.Label(left, text="原始图片").pack(anchor=tk.W)
        self.image_label = tk.Label(left, bg="#f2f2f2", width=36, height=18)
        self.image_label.pack(fill=tk.BOTH, expand=True, pady=(4, 12))

        tk.Label(right, text="Grad-CAM").pack(anchor=tk.W)
        self.gradcam_label = tk.Label(right, bg="#f2f2f2", width=36, height=18)
        self.gradcam_label.pack(fill=tk.BOTH, expand=True, pady=(4, 12))

        result_frame = tk.Frame(self.root, padx=12, pady=12)
        result_frame.pack(fill=tk.X)
        mode_names = {"bbox": "标注框定位 + CNN 数字串识别", "sequence": "整图序列模型", "single": "单数字模型"}
        default_mode_text = mode_names.get(self.mode, self.mode)
        self.result_var = tk.StringVar(value=f"预测结果：未选择图片（当前：{default_mode_text}）")
        self.confidence_var = tk.StringVar(value="置信度：-")
        self.top3_var = tk.StringVar(value="细节：-")
        tk.Label(result_frame, textvariable=self.result_var, anchor=tk.W).pack(fill=tk.X)
        tk.Label(result_frame, textvariable=self.confidence_var, anchor=tk.W).pack(fill=tk.X)
        tk.Label(result_frame, textvariable=self.top3_var, anchor=tk.W).pack(fill=tk.X)

    def choose_image(self) -> None:
        file_path = filedialog.askopenfilename(
            title="选择数字图片",
            filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp;*.webp"), ("All files", "*.*")],
        )
        if not file_path:
            return
        self._load_image(Path(file_path), "预测结果：已选择图片，等待识别")

    def load_selected_example(self) -> None:
        if not self.example_options:
            messagebox.showinfo("示例图片", "未找到可用 SVHN 示例，请使用“选择图片”手动导入。")
            return
        selected = self.example_var.get()
        image_path = self.example_options.get(selected)
        if image_path is None:
            messagebox.showerror("示例图片", "示例图片不存在或已移动。")
            return
        self._load_image(image_path, f"预测结果：已加载示例 {image_path.name}，正在识别")
        self.predict()

    def _load_image(self, image_path: Path, status_text: str) -> None:
        self.image_path = image_path
        self.original_image = Image.open(self.image_path).convert("RGB")
        self._show_image(self.original_image, self.image_label, "preview_image")
        self.gradcam_label.configure(image="", text="")
        self.result_var.set(status_text)
        self.confidence_var.set("置信度：-")
        self.top3_var.set("细节：-")

    def _show_image(self, image: Image.Image, label: tk.Label, attr_name: str) -> None:
        preview = image.copy()
        preview.thumbnail((320, 320), Image.Resampling.LANCZOS)
        tk_image = ImageTk.PhotoImage(preview)
        setattr(self, attr_name, tk_image)
        label.configure(image=tk_image)

    def _input_tensor(self) -> torch.Tensor:
        if self.original_image is None:
            raise RuntimeError("Please choose an image first.")
        image_size = int(self.config["data"]["image_size"])
        mean = [float(v) for v in self.config["data"]["mean"]]
        std = [float(v) for v in self.config["data"]["std"]]
        return single_image_tensor(self.original_image, image_size, mean, std).to(self.device)

    def predict(self) -> None:
        try:
            if self.original_image is None:
                raise RuntimeError("请先点击“选择图片”，或使用“加载示例并识别”。")
            record = self._current_annotation_record()
            if record is not None and self.model is not None:
                sequence, confidence, details = self._predict_with_boxes(record)
                self.result_var.set(f"预测结果：门牌号 {sequence}")
                self.confidence_var.set(f"平均置信度：{confidence:.2%}；定位来源：digitStruct.mat")
                self.top3_var.set("细节：" + "，".join(details))
            elif self.sequence_model is not None:
                input_tensor = preprocess_sequence_image(self.original_image, self.config).to(self.device)
                with torch.no_grad():
                    outputs = self.sequence_model(input_tensor)
                    sequences, confidences = decode_sequence(outputs)
                    length_probs = torch.softmax(outputs["length_logits"], dim=1)[0]
                    pred_len = int(length_probs.argmax().item())
                    digit_logits = outputs["digit_logits"]
                    digit_details = []
                    for pos in range(pred_len):
                        probs = torch.softmax(digit_logits[pos], dim=1)[0]
                        digit = int(probs.argmax().item())
                        digit_details.append(f"第{pos + 1}位={digit}({float(probs[digit].item()):.2%})")
                sequence = sequences[0] or "空"
                self.result_var.set(f"预测结果：门牌号 {sequence}")
                self.confidence_var.set(f"平均置信度：{confidences[0]:.2%}；长度={pred_len}({float(length_probs[pred_len].item()):.2%})")
                self.top3_var.set("细节：" + "，".join(digit_details))
            elif self.model is not None:
                input_tensor = self._input_tensor()
                with torch.no_grad():
                    logits = self.model(input_tensor)
                    probs = torch.softmax(logits, dim=1)[0]
                    top_probs, top_indices = torch.topk(probs, k=3)
                pred = int(top_indices[0].item())
                confidence = float(top_probs[0].item())
                top3 = ", ".join(f"{int(idx.item())}:{float(prob.item()):.2%}" for prob, idx in zip(top_probs, top_indices))
                self.result_var.set(f"预测结果：数字 {pred}")
                self.confidence_var.set(f"置信度：{confidence:.2%}")
                self.top3_var.set(f"Top-3：{top3}")
            else:
                raise RuntimeError("No available model was loaded.")
        except Exception as exc:
            messagebox.showerror("识别失败", str(exc))

    def show_gradcam(self) -> None:
        try:
            if self.original_image is None:
                raise RuntimeError("请先点击“选择图片”，或使用“加载示例并识别”。")
            record = self._current_annotation_record()
            if record is not None and self.model is not None:
                heatmap = self._bbox_gradcam(record)
            elif self.sequence_model is not None:
                input_tensor = preprocess_sequence_image(self.original_image, self.config).to(self.device)
                heatmap = self._sequence_gradcam(input_tensor)
            elif self.model is not None:
                input_tensor = self._input_tensor()
                gradcam = GradCAM(self.model, self.model.gradcam_target_layer())
                try:
                    heatmap, _pred, _confidence = gradcam.generate(input_tensor)
                finally:
                    gradcam.close()
            alpha = float(self.config["gradcam"]["alpha"])
            overlay = overlay_heatmap(self.original_image, heatmap, alpha=alpha)
            self._show_image(overlay, self.gradcam_label, "gradcam_image")
        except Exception as exc:
            messagebox.showerror("Grad-CAM 失败", str(exc))

    def _current_annotation_record(self):
        if self.image_path is None:
            return None
        return self.annotation_index.get(str(self.image_path.resolve()).lower())

    def _build_example_options(self, records: dict) -> dict[str, Path]:
        test_records = records.get("test", [])
        by_name = {Path(record.image_path).name.lower(): record for record in test_records}
        selected_records = []
        for name in ["14.png", "20.png", "10.png", "7.png", "2.png"]:
            record = by_name.get(name)
            if record is not None:
                selected_records.append(record)
        for record in test_records:
            if len(selected_records) >= 5:
                break
            if len(record.labels) < 2 or record in selected_records:
                continue
            selected_records.append(record)

        options: dict[str, Path] = {}
        for record in selected_records:
            image_path = Path(record.image_path)
            label_text = "".join(str(label) for label in record.labels)
            options[f"{image_path.name}（门牌号 {label_text}）"] = image_path
        return options

    def _predict_with_boxes(self, record) -> tuple[str, float, list[str]]:
        if self.original_image is None:
            raise RuntimeError("Please choose an image first.")
        image_size = int(self.config["data"]["image_size"])
        mean = [float(v) for v in self.config["data"]["mean"]]
        std = [float(v) for v in self.config["data"]["std"]]
        padding_ratio = float(self.config["data"].get("padding_ratio", 0.08))
        digits: list[str] = []
        confidences: list[float] = []
        details: list[str] = []
        for pos, box in enumerate(record.boxes):
            crop = crop_single_digit_region(self.original_image, box, padding_ratio)
            input_tensor = single_image_tensor(crop, image_size, mean, std).to(self.device)
            with torch.no_grad():
                logits = self.model(input_tensor)
                probs = torch.softmax(logits, dim=1)[0]
                pred = int(probs.argmax().item())
                confidence = float(probs[pred].item())
            digits.append(str(pred))
            confidences.append(confidence)
            details.append(f"第{pos + 1}位={pred}({confidence:.2%})")
        return "".join(digits), sum(confidences) / max(len(confidences), 1), details

    def _bbox_gradcam(self, record) -> np.ndarray:
        if self.original_image is None:
            raise RuntimeError("Please choose an image first.")
        image_w, image_h = self.original_image.size
        full_heatmap = np.zeros((image_h, image_w), dtype=np.float32)
        image_size = int(self.config["data"]["image_size"])
        mean = [float(v) for v in self.config["data"]["mean"]]
        std = [float(v) for v in self.config["data"]["std"]]
        padding_ratio = float(self.config["data"].get("padding_ratio", 0.08))
        for box in record.boxes:
            crop = crop_single_digit_region(self.original_image, box, padding_ratio)
            input_tensor = single_image_tensor(crop, image_size, mean, std).to(self.device)
            gradcam = GradCAM(self.model, self.model.gradcam_target_layer())
            try:
                heatmap, _pred, _confidence = gradcam.generate(input_tensor)
            finally:
                gradcam.close()

            pad_x = box.width * padding_ratio
            pad_y = box.height * padding_ratio
            left = max(0, int(round(box.left - pad_x)))
            top = max(0, int(round(box.top - pad_y)))
            right = min(image_w, int(round(box.left + box.width + pad_x)))
            bottom = min(image_h, int(round(box.top + box.height + pad_y)))
            resized = Image.fromarray((heatmap * 255).astype(np.uint8)).resize((right - left, bottom - top), Image.Resampling.BILINEAR)
            full_heatmap[top:bottom, left:right] = np.maximum(
                full_heatmap[top:bottom, left:right],
                np.asarray(resized).astype(np.float32) / 255.0,
            )
        return full_heatmap

    def _sequence_gradcam(self, input_tensor: torch.Tensor) -> np.ndarray:
        activations = None
        gradients = None

        def save_activation(_module, _inputs, output):
            nonlocal activations
            activations = output.detach()

        def save_gradient(_module, _grad_input, grad_output):
            nonlocal gradients
            gradients = grad_output[0].detach()

        target_layer = self.sequence_model.gradcam_target_layer()
        forward_handle = target_layer.register_forward_hook(save_activation)
        backward_handle = target_layer.register_full_backward_hook(save_gradient)
        try:
            self.sequence_model.zero_grad(set_to_none=True)
            outputs = self.sequence_model(input_tensor)
            pred_len = int(outputs["length_logits"].argmax(dim=1).item())
            score = outputs["length_logits"][:, pred_len].sum()
            for pos in range(pred_len):
                digit = int(outputs["digit_logits"][pos].argmax(dim=1).item())
                score = score + outputs["digit_logits"][pos][:, digit].sum()
            score.backward()
            if activations is None or gradients is None:
                raise RuntimeError("Grad-CAM hooks did not capture sequence activations.")
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * activations).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
            cam_np = cam.squeeze().cpu().numpy()
            return (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
        finally:
            forward_handle.remove()
            backward_handle.remove()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SVHN digit recognition GUI.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    root = tk.Tk()
    try:
        DigitRecognizerApp(root, config, model_path=args.model)
    except FileNotFoundError as exc:
        messagebox.showerror("模型不存在", f"{exc}\n\n请先运行训练脚本生成模型。")
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
