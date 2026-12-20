"""Generate crisp, Chinese-labeled PR5 charts from recomputed summary JSON using Pillow (zero extra deps)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = (
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
)

GROUP_SHORT_LABELS = {
    "group_a": "A: 普通 RAG",
    "group_b": "B: 纯本地 Agent",
    "group_c_v1": "C-v1: 路由 v1",
    "group_c_v2": "C-v2: 路由 v2",
    "group_d": "D: 云端参照",
}

CATEGORY_LABELS = {
    "factual_qa": "事实问答",
    "cross_doc_compare": "跨文档比较",
    "review_outline": "复习提纲",
    "quiz_generation": "练习生成",
    "constrained_plan": "约束计划",
    "refusal_or_recovery": "拒答/故障恢复",
}

PALETTE = {
    "bg": "#FFFFFF",
    "card": "#F8FAFC",
    "grid": "#E2E8F0",
    "axis": "#475569",
    "text": "#0F172A",
    "muted": "#64748B",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "amber": "#D97706",
    "purple": "#7C3AED",
    "rose": "#E11D48",
    "slate": "#64748B",
    "green": "#16A34A",
}


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in FONT_CANDIDATES:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: Any) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def _draw_centered_text(draw: ImageDraw.ImageDraw, cx: float, y: float, text: str, font: Any, fill: str) -> None:
    tw, _ = _text_size(draw, text, font)
    draw.text((cx - tw / 2, y), text, font=font, fill=fill)


def _new_canvas(width: int, height: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (width, height), PALETTE["bg"])
    return img, ImageDraw.Draw(img)


def _draw_grouped_bar_chart(
    summary: dict[str, Any],
    out_path: Path,
) -> Path:
    """Chart 1: Main 60-task Success Rate & Citation Quality across A/B/C-v1/C-v2/D."""
    W, H = 1600, 920
    img, draw = _new_canvas(W, H)
    f_title = _load_font(34)
    f_sub = _load_font(20)
    f_label = _load_font(20)
    f_val = _load_font(17)
    f_legend = _load_font(20)

    main = summary.get("main_60") or {}
    groups = [g for g in ("group_a", "group_b", "group_c_v1", "group_c_v2", "group_d") if g in main]
    has_human = all("human_blind_metrics" in main[g] for g in groups) and len(groups) > 0

    draw.text((64, 34), "图 1：PR5 60 题冻结测试集主实验 — 成功率与引用质量对比", font=f_title, fill=PALETTE["text"])
    sub = (
        "严格区分程序约束通过率、人工盲评端到端成功率、引用有效率与人工引用支持率（n=60/组）"
        if has_human
        else "程序严格约束通过率、引用有效率与事后自动支持率（待人工盲评合入，n=60/组）"
    )
    draw.text((64, 82), sub, font=f_sub, fill=PALETTE["muted"])

    if has_human:
        series = [
            ("程序严格通过率", PALETTE["blue"], lambda g: main[g]["strict_constraint_rate"] * 100.0),
            ("人工盲评端到端成功率", PALETTE["green"], lambda g: main[g]["human_blind_metrics"]["end_to_end_success_rate"] * 100.0),
            ("引用有效率（程序）", PALETTE["amber"], lambda g: main[g]["citation_validity_rate"] * 100.0),
            ("人工引用支持率", PALETTE["purple"], lambda g: main[g]["human_blind_metrics"]["human_citation_support_rate"] * 100.0),
        ]
    else:
        series = [
            ("程序基础通过率", PALETTE["teal"], lambda g: main[g]["basic_program_rate"] * 100.0),
            ("程序严格通过率", PALETTE["blue"], lambda g: main[g]["strict_constraint_rate"] * 100.0),
            ("引用有效率（程序）", PALETTE["amber"], lambda g: main[g]["citation_validity_rate"] * 100.0),
            (
                "事后 check_support 通过率",
                PALETTE["purple"],
                lambda g: ((main[g].get("posthoc_support_audit") or {}).get("checker_supported_claim_rate") or 0.0) * 100.0,
            ),
        ]

    # Legend
    lx = 64
    ly = 128
    for name, color, _fn in series:
        draw.rectangle([lx, ly + 4, lx + 24, ly + 22], fill=color)
        draw.text((lx + 32, ly), name, font=f_legend, fill=PALETTE["text"])
        tw, _ = _text_size(draw, name, f_legend)
        lx += tw + 64

    left, top, right, bottom = 110, 190, W - 70, H - 120
    plot_w = right - left
    plot_h = bottom - top

    # Horizontal gridlines (0..100%)
    for pct in (0, 20, 40, 60, 80, 100):
        y = bottom - (pct / 100.0) * plot_h
        draw.line([(left, y), (right, y)], fill=PALETTE["grid"], width=2)
        tw, th = _text_size(draw, f"{pct}%", f_label)
        draw.text((left - tw - 16, y - th / 2), f"{pct}%", font=f_label, fill=PALETTE["axis"])

    draw.line([(left, bottom), (right, bottom)], fill=PALETTE["axis"], width=3)
    draw.line([(left, top), (left, bottom)], fill=PALETTE["axis"], width=3)

    if groups:
        cluster_w = plot_w / len(groups)
        bar_w = min(56, (cluster_w * 0.76) / len(series))
        gap = 8
        total_bars_w = len(series) * bar_w + (len(series) - 1) * gap

        for gi, g in enumerate(groups):
            cx = left + (gi + 0.5) * cluster_w
            start_x = cx - total_bars_w / 2
            for si, (_sname, color, fn) in enumerate(series):
                val = max(0.0, min(100.0, float(fn(g))))
                bx0 = start_x + si * (bar_w + gap)
                bx1 = bx0 + bar_w
                by0 = bottom - (val / 100.0) * plot_h
                draw.rounded_rectangle([bx0, by0, bx1, bottom], radius=4, fill=color)
                _draw_centered_text(draw, (bx0 + bx1) / 2, by0 - 24, f"{val:.1f}%", f_val, PALETTE["text"])
            _draw_centered_text(draw, cx, bottom + 22, GROUP_SHORT_LABELS.get(g, g), f_label, PALETTE["text"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def _draw_category_heatmap(summary: dict[str, Any], out_path: Path) -> Path:
    """Chart 2: Per-category (6 categories x 5 groups) success heatmap."""
    W, H = 1520, 860
    img, draw = _new_canvas(W, H)
    f_title = _load_font(34)
    f_sub = _load_font(20)
    f_hdr = _load_font(22)
    f_cell = _load_font(24)
    f_small = _load_font(17)

    main = summary.get("main_60") or {}
    groups = [g for g in ("group_a", "group_b", "group_c_v1", "group_c_v2", "group_d") if g in main]
    cats = list(CATEGORY_LABELS.keys())
    has_human = all("human_blind_metrics" in main[g] for g in groups) and len(groups) > 0

    metric_name = "人工盲评端到端成功题数（每类 10 题）" if has_human else "程序严格约束通过题数（每类 10 题）"
    draw.text((64, 34), "图 2：六类任务分项表现热力图（60 题冻结测试集）", font=f_title, fill=PALETTE["text"])
    draw.text((64, 82), f"单元格显示：{metric_name}", font=f_sub, fill=PALETTE["muted"])

    left, top = 260, 180
    col_w = 230
    row_h = 96

    for ci, g in enumerate(groups):
        cx = left + ci * col_w + col_w / 2
        _draw_centered_text(draw, cx, top - 44, GROUP_SHORT_LABELS.get(g, g), f_hdr, PALETTE["text"])

    for ri, cat in enumerate(cats):
        ry0 = top + ri * row_h
        ry1 = ry0 + row_h - 10
        draw.text((54, ry0 + 30), CATEGORY_LABELS[cat], font=f_hdr, fill=PALETTE["text"])
        for ci, g in enumerate(groups):
            rx0 = left + ci * col_w + 8
            rx1 = rx0 + col_w - 16
            cinfo = (main[g].get("by_category") or {}).get(cat) or {}
            tot = max(int(cinfo.get("total") or 10), 1)
            val = (
                int(cinfo.get("human_e2e_success") or 0)
                if has_human
                else int(cinfo.get("strict_passed") or 0)
            )
            ratio = val / tot
            # Smooth color interpolation from soft rose -> amber -> emerald
            if ratio >= 0.85:
                bg = "#16A34A"
                fg = "#FFFFFF"
            elif ratio >= 0.70:
                bg = "#86EFAC"
                fg = "#0F172A"
            elif ratio >= 0.50:
                bg = "#FDE68A"
                fg = "#0F172A"
            else:
                bg = "#FCA5A5"
                fg = "#0F172A"
            draw.rounded_rectangle([rx0, ry0, rx1, ry1], radius=10, fill=bg, outline="#CBD5E1", width=2)
            _draw_centered_text(draw, (rx0 + rx1) / 2, ry0 + 18, f"{val}/{tot} ({ratio*100:.0f}%)", f_cell, fg)
            if has_human:
                strict_v = int(cinfo.get("strict_passed") or 0)
                _draw_centered_text(draw, (rx0 + rx1) / 2, ry0 + 54, f"程序 {strict_v}/{tot}", f_small, fg)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def _draw_latency_cost_chart(summary: dict[str, Any], out_path: Path) -> Path:
    """Chart 3: Dual-panel Latency (Median + P95) & Total Cloud Cost across groups."""
    W, H = 1600, 860
    img, draw = _new_canvas(W, H)
    f_title = _load_font(34)
    f_sub = _load_font(20)
    f_hdr = _load_font(24)
    f_label = _load_font(19)
    f_val = _load_font(17)

    main = summary.get("main_60") or {}
    groups = [g for g in ("group_a", "group_b", "group_c_v1", "group_c_v2", "group_d") if g in main]

    draw.text((64, 34), "图 3：端到端延迟（中位数 / P95）与云端 API 总费用对比", font=f_title, fill=PALETTE["text"])
    draw.text((64, 82), "冷启动耗时单独记录；本地推理无 API 费用但消耗本地算力与等待时间（价格表日期 2026-12-08）", font=f_sub, fill=PALETTE["muted"])

    # Left Panel: Latency
    p1_l, p1_t, p1_r, p1_b = 110, 210, 790, 740
    draw.text((p1_l, 148), "端到端耗时（秒）：中位数 vs P95", font=f_hdr, fill=PALETTE["text"])
    draw.rectangle([p1_l + 380, 152, p1_l + 402, 170], fill=PALETTE["blue"])
    draw.text((p1_l + 410, 148), "中位数", font=f_label, fill=PALETTE["text"])
    draw.rectangle([p1_l + 495, 152, p1_l + 517, 170], fill=PALETTE["rose"])
    draw.text((p1_l + 525, 148), "P95", font=f_label, fill=PALETTE["text"])

    max_lat_s = max(
        [20.0] + [float((main[g].get("latency") or {}).get("p95_ms") or 0.0) / 1000.0 for g in groups]
    )
    lat_ceil = max(40.0, ((int(max_lat_s) // 40) + 1) * 40.0)

    for step in range(5):
        v = lat_ceil * step / 4.0
        y = p1_b - (v / lat_ceil) * (p1_b - p1_t)
        draw.line([(p1_l, y), (p1_r, y)], fill=PALETTE["grid"], width=2)
        tw, th = _text_size(draw, f"{v:.0f}s", f_label)
        draw.text((p1_l - tw - 12, y - th / 2), f"{v:.0f}s", font=f_label, fill=PALETTE["axis"])
    draw.line([(p1_l, p1_b), (p1_r, p1_b)], fill=PALETTE["axis"], width=3)
    draw.line([(p1_l, p1_t), (p1_l, p1_b)], fill=PALETTE["axis"], width=3)

    if groups:
        cw = (p1_r - p1_l) / len(groups)
        bw = 38
        for gi, g in enumerate(groups):
            cx = p1_l + (gi + 0.5) * cw
            med_s = float((main[g].get("latency") or {}).get("median_ms") or 0.0) / 1000.0
            p95_s = float((main[g].get("latency") or {}).get("p95_ms") or 0.0) / 1000.0
            for offset, val_s, color in ((-bw - 4, med_s, PALETTE["blue"]), (4, p95_s, PALETTE["rose"])):
                x0 = cx + offset
                x1 = x0 + bw
                y0 = p1_b - (val_s / lat_ceil) * (p1_b - p1_t)
                draw.rounded_rectangle([x0, y0, x1, p1_b], radius=4, fill=color)
                _draw_centered_text(draw, (x0 + x1) / 2, y0 - 24, f"{val_s:.1f}s", f_val, PALETTE["text"])
            short = GROUP_SHORT_LABELS.get(g, g).split(":")[0]
            _draw_centered_text(draw, cx, p1_b + 18, short, f_label, PALETTE["text"])

    # Right Panel: Total Cost & Cloud Calls
    p2_l, p2_t, p2_r, p2_b = 910, 210, 1530, 740
    draw.text((p2_l, 148), "60 题云端总费用（¥）与调用次数", font=f_hdr, fill=PALETTE["text"])
    max_cost = max([0.2] + [float(main[g].get("cost_cny_total") or 0.0) for g in groups])
    cost_ceil = max(0.25, round(max_cost * 1.25, 2))

    for step in range(5):
        v = cost_ceil * step / 4.0
        y = p2_b - (v / cost_ceil) * (p2_b - p2_t)
        draw.line([(p2_l, y), (p2_r, y)], fill=PALETTE["grid"], width=2)
        tw, th = _text_size(draw, f"¥{v:.2f}", f_label)
        draw.text((p2_l - tw - 12, y - th / 2), f"¥{v:.2f}", font=f_label, fill=PALETTE["axis"])
    draw.line([(p2_l, p2_b), (p2_r, p2_b)], fill=PALETTE["axis"], width=3)
    draw.line([(p2_l, p2_t), (p2_l, p2_b)], fill=PALETTE["axis"], width=3)

    bar_colors = [PALETTE["slate"], PALETTE["teal"], PALETTE["blue"], PALETTE["purple"], PALETTE["amber"]]
    if groups:
        cw = (p2_r - p2_l) / len(groups)
        bw = 58
        for gi, g in enumerate(groups):
            cx = p2_l + (gi + 0.5) * cw
            cost = float(main[g].get("cost_cny_total") or 0.0)
            calls = int(main[g].get("cloud_calls_total") or 0)
            y0 = p2_b - (cost / cost_ceil) * (p2_b - p2_t)
            draw.rounded_rectangle([cx - bw / 2, y0, cx + bw / 2, p2_b], radius=5, fill=bar_colors[gi % len(bar_colors)])
            _draw_centered_text(draw, cx, y0 - 44, f"¥{cost:.3f}", f_val, PALETTE["text"])
            _draw_centered_text(draw, cx, y0 - 22, f"({calls}次)", f_val, PALETTE["muted"])
            short = GROUP_SHORT_LABELS.get(g, g).split(":")[0]
            _draw_centered_text(draw, cx, p2_b + 18, short, f_label, PALETTE["text"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def _draw_ablations_and_triggers_chart(summary: dict[str, Any], out_path: Path) -> Path:
    """Chart 4: 3-panel Ablation 1 (Repair), Ablation 2 (Cloud Cap 0/1/2), and Escalation Triggers."""
    W, H = 1680, 860
    img, draw = _new_canvas(W, H)
    f_title = _load_font(32)
    f_sub = _load_font(19)
    f_hdr = _load_font(22)
    f_label = _load_font(16)
    f_val = _load_font(16)

    draw.text((54, 30), "图 4：三项消融实验与云端升级触发分布", font=f_title, fill=PALETTE["text"])
    draw.text(
        (54, 74),
        "左：消融一（B 保留 vs 去除修复，n=60） | 中：消融二（C-v2 预算 0/1/2 支持性干净率与费用，n=20） | 右：C-v1/C-v2 触发分布（n=60）",
        font=f_sub,
        fill=PALETTE["muted"],
    )

    # Panel 1: Ablation 1 (n=60)
    p1_l, p1_t, p1_r, p1_b = 75, 245, 525, 720
    draw.text((p1_l, 145), "消融一：有界修复与重试（n=60）", font=f_hdr, fill=PALETTE["text"])
    draw.text((p1_l, 180), "程序严格通过率与 5 例故障恢复率", font=f_label, fill=PALETTE["muted"])
    for pct in (0, 50, 100):
        y = p1_b - (pct / 100.0) * (p1_b - p1_t)
        draw.line([(p1_l, y), (p1_r, y)], fill=PALETTE["grid"], width=1)
    draw.line([(p1_l, p1_b), (p1_r, p1_b)], fill=PALETTE["axis"], width=3)
    draw.line([(p1_l, p1_t), (p1_l, p1_b)], fill=PALETTE["axis"], width=3)
    ab1 = summary.get("ablation_1_no_repair")
    if ab1:
        b_rep = ab1["group_b_with_repair"]
        b_no = ab1["group_b_no_repair"]
        bars1 = [
            ("总严格通过\n(B 有修复)", b_rep["strict_constraint_rate"] * 100.0, PALETTE["blue"]),
            ("总严格通过\n(B 去修复)", b_no["strict_constraint_rate"] * 100.0, PALETTE["rose"]),
            ("故障恢复\n(B 有修复)", (b_rep["fault_recovery_strict_passed"] / max(b_rep["fault_recovery_total"], 1)) * 100.0, PALETTE["teal"]),
            ("故障恢复\n(B 去修复)", (b_no["fault_recovery_strict_passed"] / max(b_no["fault_recovery_total"], 1)) * 100.0, PALETTE["amber"]),
        ]
        cw = (p1_r - p1_l) / len(bars1)
        bw = 54
        for idx, (lbl, pct, col) in enumerate(bars1):
            cx = p1_l + (idx + 0.5) * cw
            y0 = p1_b - (pct / 100.0) * (p1_b - p1_t)
            if pct > 0:
                draw.rounded_rectangle([cx - bw / 2, y0, cx + bw / 2, p1_b], radius=4, fill=col)
            _draw_centered_text(draw, cx, y0 - 24, f"{pct:.1f}%", f_val, PALETTE["text"])
            for li, line in enumerate(lbl.split("\n")):
                _draw_centered_text(draw, cx, p1_b + 16 + li * 22, line, f_label, PALETTE["text"])

    # Panel 2: Ablation 2 (n=20) — plot check_support clean task rate (posthoc for B, online for C-v2 cap 0/1/2) + cost
    p2_l, p2_t, p2_r, p2_b = 605, 245, 1085, 720
    draw.text((p2_l, 145), "消融二：C-v2 云端上限 0/1/2（n=20）", font=f_hdr, fill=PALETTE["text"])
    draw.text((p2_l, 180), "可答题支持性校验通过率（18 题）与费用", font=f_label, fill=PALETTE["muted"])
    for pct in (0, 50, 100):
        y = p2_b - (pct / 100.0) * (p2_b - p2_t)
        draw.line([(p2_l, y), (p2_r, y)], fill=PALETTE["grid"], width=1)
    draw.line([(p2_l, p2_b), (p2_r, p2_b)], fill=PALETTE["axis"], width=3)
    draw.line([(p2_l, p2_t), (p2_l, p2_b)], fill=PALETTE["axis"], width=3)
    ab2 = summary.get("ablation_2_cloud_budget")
    if ab2:
        def _sup_rate(m: dict[str, Any]) -> float:
            if m.get("online_support_pass_rate") is not None:
                return float(m["online_support_pass_rate"]) * 100.0
            ph = m.get("posthoc_support_audit") or {}
            if ph.get("checker_clean_task_rate") is not None:
                return float(ph["checker_clean_task_rate"]) * 100.0
            return float(m.get("strict_constraint_rate") or 0.0) * 100.0

        entries2 = [
            ("B 基线\n(0次)", ab2.get("group_b_ref_20"), PALETTE["slate"]),
            ("C-v2\n上限 0", ab2.get("cv2_cap0_20"), PALETTE["teal"]),
            ("C-v2\n上限 1", ab2.get("cv2_cap1_20"), PALETTE["blue"]),
            ("C-v2\n上限 2", ab2.get("cv2_cap2_20"), PALETTE["purple"]),
        ]
        entries2 = [(l, m, c) for l, m, c in entries2 if m is not None]
        cw = (p2_r - p2_l) / max(len(entries2), 1)
        bw = 56
        for idx, (lbl, m, col) in enumerate(entries2):
            cx = p2_l + (idx + 0.5) * cw
            pct = _sup_rate(m)
            cost = float(m.get("cost_cny_total") or 0.0)
            calls = int(m.get("cloud_calls_total") or 0)
            y0 = p2_b - (pct / 100.0) * (p2_b - p2_t)
            draw.rounded_rectangle([cx - bw / 2, y0, cx + bw / 2, p2_b], radius=4, fill=col)
            _draw_centered_text(draw, cx, y0 - 46, f"{pct:.1f}%", f_val, PALETTE["text"])
            _draw_centered_text(draw, cx, y0 - 24, f"{calls}次 ¥{cost:.3f}", f_val, PALETTE["muted"])
            for li, line in enumerate(lbl.split("\n")):
                _draw_centered_text(draw, cx, p2_b + 16 + li * 22, line, f_label, PALETTE["text"])

    # Panel 3: Escalation Trigger Distribution (C-v1 & C-v2 on 60 tasks)
    p3_l, p3_t, p3_r, p3_b = 1165, 245, 1630, 720
    draw.text((p3_l, 145), "升级触发分布（60 题）", font=f_hdr, fill=PALETTE["text"])
    draw.rectangle([p3_l, 182, p3_l + 20, 198], fill=PALETTE["blue"])
    draw.text((p3_l + 26, 179), "C-v1 (总 0 次)", font=f_label, fill=PALETTE["text"])
    draw.rectangle([p3_l + 150, 182, p3_l + 170, 198], fill=PALETTE["purple"])
    draw.text((p3_l + 176, 179), "C-v2 (总 16 次)", font=f_label, fill=PALETTE["text"])
    draw.line([(p3_l, p3_b), (p3_r, p3_b)], fill=PALETTE["axis"], width=3)
    draw.line([(p3_l, p3_t), (p3_l, p3_b)], fill=PALETTE["axis"], width=3)

    main = summary.get("main_60") or {}
    c1_trigs = (main.get("group_c_v1") or {}).get("escalation_trigger_counts") or {}
    c2_trigs = (main.get("group_c_v2") or {}).get("escalation_trigger_counts") or {}
    trig_keys = [
        ("v1_T1_structured_output_invalid", "T1\n结构错"),
        ("v1_T2_tool_call_or_arg_failed", "T2\n工具错"),
        ("v1_T3_validation_failed", "T3\n校验错"),
        ("v2_T4_support_unsupported", "T4\n不支持"),
        ("v2_T5_low_retrieval_confidence", "T5\n低置信"),
    ]
    max_t = max([4] + [int(c1_trigs.get(k, 0)) for k, _ in trig_keys] + [int(c2_trigs.get(k, 0)) for k, _ in trig_keys])
    cw = (p3_r - p3_l) / len(trig_keys)
    bw = 26
    for idx, (tk, lbl) in enumerate(trig_keys):
        cx = p3_l + (idx + 0.5) * cw
        v1_cnt = int(c1_trigs.get(tk, 0))
        v2_cnt = int(c2_trigs.get(tk, 0))
        for offset, val, col in ((-bw - 2, v1_cnt, PALETTE["blue"]), (2, v2_cnt, PALETTE["purple"])):
            x0 = cx + offset
            x1 = x0 + bw
            y0 = p3_b - (val / max(max_t, 1)) * (p3_b - p3_t)
            if val > 0:
                draw.rounded_rectangle([x0, y0, x1, p3_b], radius=3, fill=col)
            _draw_centered_text(draw, (x0 + x1) / 2, y0 - 22, str(val), f_val, PALETTE["text"])
        for li, line in enumerate(lbl.split("\n")):
            _draw_centered_text(draw, cx, p3_b + 16 + li * 22, line, f_label, PALETTE["text"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def generate_pr5_charts(summary_path: Path, charts_dir: Path) -> list[Path]:
    """Generate all 4 PR5 report PNG charts from the recomputed summary JSON."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    charts_dir.mkdir(parents=True, exist_ok=True)
    generated = [
        _draw_grouped_bar_chart(summary, charts_dir / "pr5_main_success_and_citation.png"),
        _draw_category_heatmap(summary, charts_dir / "pr5_category_heatmap.png"),
        _draw_latency_cost_chart(summary, charts_dir / "pr5_cost_latency_pareto.png"),
        _draw_ablations_and_triggers_chart(summary, charts_dir / "pr5_ablations_and_triggers.png"),
    ]
    return generated
