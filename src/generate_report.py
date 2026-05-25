from __future__ import annotations

import argparse
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_FILE = "CNN街景门牌号数字识别研究报告.docx"


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def set_font(run, font_name: str = "Microsoft YaHei") -> None:
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)


def add_paragraph(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.line_spacing = 1.1
    paragraph.paragraph_format.space_after = Pt(6)
    run = paragraph.add_run(text)
    set_font(run)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    paragraph = doc.add_heading(text, level=level)
    for run in paragraph.runs:
        set_font(run)


def shade(cell, fill: str = "F2F4F7") -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run(text)
    run.bold = bold
    set_font(run)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def add_caption(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(8)
    run = paragraph.add_run(text)
    set_font(run)
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(89, 89, 89)


def add_image(doc: Document, path: Path, caption: str, width: float = 5.8) -> None:
    if not path.exists():
        add_paragraph(doc, f"图像未生成：{path}")
        return
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(path), width=Inches(width))
    add_caption(doc, caption)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], widths_cm: list[float]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for idx, header in enumerate(headers):
        cell_text(table.rows[0].cells[idx], header, bold=True)
        shade(table.rows[0].cells[idx])
    for row_data in rows:
        row = table.add_row().cells
        for idx, value in enumerate(row_data):
            cell_text(row[idx], str(value))
    for row in table.rows:
        for idx, width in enumerate(widths_cm):
            row.cells[idx].width = Cm(width)


def parse_classification_report(text: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 5 and parts[0].isdigit():
            rows.append(parts)
    return rows


def configure_styles(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.1


def build_report(output_path: Path) -> None:
    logs = resolve_path("outputs/logs")
    figures = resolve_path("outputs/figures")

    counts = read_json(logs / "processed_counts.json")
    training = read_json(logs / "training_summary.json")
    single_eval = read_json(logs / "evaluation_metrics.json")
    bbox_eval = read_json(logs / "bbox_sequence_evaluation_metrics.json")
    report_text = (logs / "classification_report.txt").read_text(encoding="utf-8")

    doc = Document()
    configure_styles(doc)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("基于 CNN 可解释性的街景门牌号数字识别研究报告")
    set_font(run)
    run.bold = True
    run.font.size = Pt(22)
    run.font.color.rgb = RGBColor(11, 37, 69)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("SVHN 数据集；digitStruct 定位；CNN 分类；Grad-CAM 可解释性")
    set_font(run)
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(89, 89, 89)

    add_heading(doc, "摘要", 1)
    add_paragraph(
        doc,
        "本项目针对 SVHN 街景门牌号数据集完成数字识别系统。单数字识别部分使用 digitStruct.mat 中的边界框裁剪数字，"
        "训练 CNN 分类器；完整门牌号识别部分采用“边界框定位 + CNN 逐位分类 + 从左到右拼接”的两阶段流程，"
        "能够对一张门牌号图片输出完整数字串，而不是只输出单个数字。项目还包含训练曲线、混淆矩阵、Grad-CAM 热力图和 tkinter GUI。",
    )

    add_heading(doc, "1. 数据集与预处理", 1)
    add_paragraph(
        doc,
        "原始数据位于 data/raw/train/train 和 data/raw/test/test。digitStruct.mat 提供每张图片中所有数字的 label、left、top、width、height。"
        "其中 SVHN 的 label=10 表示数字 0，预处理脚本已统一转换为 0。",
    )
    add_table(
        doc,
        ["数据集", "样本数量", "来源", "用途"],
        [
            ["train", str(sum(counts["train"].values())), "官方 train 裁剪后 90%", "训练 CNN"],
            ["val", str(sum(counts["val"].values())), "官方 train 裁剪后 10%", "验证与调参"],
            ["test", str(sum(counts["test"].values())), "官方 test 裁剪结果", "最终测试"],
        ],
        [2.6, 2.8, 5.2, 4.2],
    )
    add_caption(doc, "表 1 数据划分")
    add_image(doc, figures / "sample_digits.png", "图 1 裁剪后的数字样本", 5.6)
    add_image(doc, figures / "class_distribution.png", "图 2 类别分布", 5.8)

    add_heading(doc, "2. 模型与完整门牌号识别流程", 1)
    add_paragraph(
        doc,
        "CNN 输入为 3 x 32 x 32 RGB 图像，包含三个卷积块，每个卷积块由 Conv2d、BatchNorm2d、ReLU 和 MaxPool2d 组成。"
        "完整门牌号识别时，系统先读取该图片在 digitStruct.mat 中的所有数字框，按 left 坐标排序，再逐个裁剪并输入 CNN，"
        "最后拼接得到完整门牌号字符串。",
    )
    add_table(
        doc,
        ["指标", "结果"],
        [
            ["单数字最佳验证准确率", f"{training['best_val_acc']:.2%}"],
            ["单数字测试准确率", f"{single_eval['test_accuracy']:.2%}"],
            ["完整门牌号整串测试准确率", f"{bbox_eval['test_exact_acc']:.2%}"],
            ["完整门牌号逐位数字准确率", f"{bbox_eval['test_digit_acc']:.2%}"],
            ["单数字 CNN 参数量", "约 62.06 万"],
        ],
        [6.0, 8.8],
    )
    add_caption(doc, "表 2 核心实验结果")

    add_heading(doc, "3. 训练过程", 1)
    add_paragraph(
        doc,
        "本次训练使用 Adam 优化器，learning rate 为 0.001，batch size 为 128。训练集使用随机旋转、轻微平移和亮度/对比度扰动，"
        "验证集和测试集仅做尺寸统一与归一化。训练过程中保存验证准确率最高的模型到 outputs/models/best_cnn.pth。",
    )
    add_image(doc, figures / "training_curve.png", "图 3 训练与验证曲线", 5.8)

    add_heading(doc, "4. 测试结果分析", 1)
    add_paragraph(
        doc,
        f"单数字分类器在测试集上的准确率为 {single_eval['test_accuracy']:.2%}。在完整门牌号识别上，"
        f"使用 digitStruct 定位后逐位分类，整串完全正确率为 {bbox_eval['test_exact_acc']:.2%}，"
        f"逐位数字准确率为 {bbox_eval['test_digit_acc']:.2%}。整串准确率比单数字准确率更严格，因为任意一位数字错误都会导致整串错误。",
    )
    add_table(doc, ["数字", "Precision", "Recall", "F1-score", "Support"], parse_classification_report(report_text), [2, 3, 3, 3, 3])
    add_caption(doc, "表 3 单数字分类报告")
    add_image(doc, figures / "confusion_matrix.png", "图 4 单数字混淆矩阵", 5.6)

    add_heading(doc, "5. Grad-CAM 可解释性", 1)
    add_paragraph(
        doc,
        "Grad-CAM 以最后一层卷积层为目标层，展示 CNN 在进行数字分类时重点关注的图像区域。热力图越亮，说明该区域对当前预测贡献越大。"
        "可解释性结果有助于判断模型是否主要关注数字笔画，而不是背景噪声。",
    )
    add_image(doc, figures / "gradcam_examples.png", "图 5 Grad-CAM 示例", 5.8)

    add_heading(doc, "6. GUI 系统", 1)
    add_paragraph(
        doc,
        "GUI 使用 tkinter 实现。选择 SVHN 原始 train/test 图片时，系统会自动匹配 digitStruct 标注框，输出完整门牌号字符串、平均置信度和逐位预测结果。"
        "界面保留“选择图片”按钮用于导入本地图片，同时加入“示例图片”下拉框和“加载示例并识别”按钮，"
        "可以直接演示从图片选择到完整门牌号识别的流程。这修正了早期版本只能输出单个数字的问题。",
    )

    add_heading(doc, "7. 总结与改进方向", 1)
    add_paragraph(
        doc,
        "项目已完成数据预处理、CNN 训练、完整门牌号识别、评估图表、Grad-CAM 可解释性和 GUI。"
        "目前两阶段方法依赖 SVHN 标注框完成定位，后续若要识别任意未标注图片，应进一步训练数字检测模型或端到端序列模型。",
    )

    add_heading(doc, "附录：主要运行命令", 1)
    add_table(
        doc,
        ["步骤", "命令"],
        [
            ["数据预处理", "python -m src.prepare_svhn --config configs/default.yaml --force"],
            ["单数字训练", "python -m src.train --config configs/default.yaml --epochs 10"],
            ["单数字评估", "python -m src.evaluate --config configs/default.yaml"],
            ["完整门牌号评估", "python -m src.evaluate_bbox_sequence --config configs/default.yaml"],
            ["Grad-CAM", "python -m src.explain_gradcam --config configs/default.yaml"],
            ["GUI", "python -m src.gui_app --config configs/default.yaml"],
        ],
        [3.2, 11.6],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the project DOCX report.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default=str(Path("report") / REPORT_FILE))
    args = parser.parse_args()
    build_report(resolve_path(args.output))
    print(resolve_path(args.output))


if __name__ == "__main__":
    main()
