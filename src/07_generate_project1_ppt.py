"""Step 7: Generate a standard research-format PowerPoint (.pptx) AND a browser-interactive
HTML slide deck for Project 1, exporting both to outputs/ and the user's Desktop.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

from cellgemma_utils import OUTPUT_DIR

DESKTOP_DIR = Path(r"C:\Users\ashwini25177\Desktop")
FIG_DIR = OUTPUT_DIR / "figures"

# Cohesive Academic Research Palette
NAVY = RGBColor(11, 19, 43)       # #0B132B
SLATE_DARK = RGBColor(28, 37, 65) # #1C2541
TEAL = RGBColor(13, 148, 136)     # #0D9488
TEAL_LIGHT = RGBColor(204, 251, 241)
BLUE = RGBColor(37, 99, 235)      # #2563EB
BLUE_LIGHT = RGBColor(219, 234, 254)
ROSE = RGBColor(225, 29, 72)      # #E11D48
ROSE_LIGHT = RGBColor(255, 228, 230)
AMBER = RGBColor(217, 119, 6)     # #D97706
AMBER_LIGHT = RGBColor(254, 243, 199)
BG_LIGHT = RGBColor(248, 250, 252)
WHITE = RGBColor(255, 255, 255)
BORDER = RGBColor(203, 213, 225)
TEXT_DARK = RGBColor(15, 23, 42)
TEXT_MUTED = RGBColor(71, 85, 105)


def make_figures(
    renorm_df: pd.DataFrame,
    pca_df: pd.DataFrame,
    prog_df: pd.DataFrame,
    e2e_df: pd.DataFrame,
    oracle_df: pd.DataFrame,
) -> dict[str, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1", "axes.linewidth": 0.9})

    # --- Fig 1: Cross-assay protein-coding re-normalization uplift ---
    sel_ids = [
        "Embryo_Female_GermCell",
        "Embryo_NeuralCrest",
        "Fetal_Kidney_Podocyte",
        "Fetal_Lung_Epithelium",
        "Embryo_Male_GermCell",
        "Cao_Fetal_Heart_All",
        "Cao_Fetal_Telencephalon_GlutNeuron",
    ]
    sub_r = renorm_df[renorm_df["lineage_id"].isin(sel_ids)].copy()
    sub_r["short"] = (
        sub_r["lineage_id"]
        .str.replace("Cao_Fetal_", "Cao ", regex=False)
        .str.replace("Embryo_", "", regex=False)
        .str.replace("_", " ", regex=False)
    )
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=300)
    y = np.arange(len(sub_r))
    h = 0.36
    ax.barh(y + h / 2, sub_r["raw_top1k_jaccard"], height=h, color="#3B82F6", label="Raw Atlas CP10k")
    ax.barh(y - h / 2, sub_r["common10k_top1k_jaccard"], height=h, color="#0D9488", label="Common-10,956 Coding Renorm")
    for idx, (_, r) in enumerate(sub_r.iterrows()):
        ax.text(r["raw_top1k_jaccard"] + 0.004, idx + h / 2, f"{r['raw_top1k_jaccard']:.4f}", va="center", fontsize=8.5, color="#1E3A8A")
        ax.text(r["common10k_top1k_jaccard"] + 0.004, idx - h / 2, f"{r['common10k_top1k_jaccard']:.4f}", va="center", fontsize=8.5, fontweight="bold", color="#0F766E")
    ax.set_yticks(y)
    ax.set_yticklabels(sub_r["short"], fontsize=9.5)
    ax.set_xlim(0, 0.31)
    ax.set_xlabel("Top-1,000 Expressed Gene Jaccard Similarity vs. H1 hESC Control", fontsize=9.5, fontweight="bold")
    ax.set_title("Cross-Assay Coding-Gene Normalization Improves Cell-Sentence Alignment", fontsize=11, fontweight="bold", pad=10, color="#0F172A")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5, loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.invert_yaxis()
    plt.tight_layout()
    fig1 = FIG_DIR / "fig1_renorm_uplift.png"
    fig.savefig(fig1, dpi=300)
    plt.close(fig)

    # --- Fig 2: 2D Developmental PCA Manifold + Perturbation Vectors ---
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=300)
    h1 = pca_df[pca_df["kind"] == "hESC_Control"].iloc[0]
    early = pca_df[(pca_df["kind"] == "Developmental_Lineage") & (~pca_df["node"].str.startswith("Cao_")) & (~pca_df["node"].str.contains("Male_|Testis|Epididymis"))]
    gonad = pca_df[pca_df["node"].str.contains("Male_|Testis|Epididymis")]
    cao = pca_df[pca_df["node"].str.startswith("Cao_")]
    perts = pca_df[pca_df["kind"] == "Perturbed_H1_Endpoint"]

    ax.scatter(early["pc1"], early["pc2"], s=65, c="#2563EB", edgecolors="white", linewidth=0.8, label="Embryo & Fetal (10x)", zorder=3)
    ax.scatter(gonad["pc1"], gonad["pc2"], s=65, c="#7C3AED", marker="^", edgecolors="white", linewidth=0.8, label="Embryonic Male Gonad", zorder=3)
    ax.scatter(cao["pc1"], cao["pc2"], s=65, c="#0D9488", marker="s", edgecolors="white", linewidth=0.8, label="Cao Fetal Organs (sci-RNA-seq3)", zorder=3)
    ax.scatter(perts["pc1"], perts["pc2"], s=55, c="#E11D48", edgecolors="white", linewidth=0.8, label="H1 + CRISPRi Endpoint", zorder=4)
    ax.scatter([h1["pc1"]], [h1["pc2"]], s=150, c="#F59E0B", marker="*", edgecolors="#0F172A", linewidth=0.9, label="H1 hESC Control", zorder=5)

    for _, p in perts.iterrows():
        ax.annotate("", xy=(p["pc1"], p["pc2"]), xytext=(h1["pc1"], h1["pc2"]),
                    arrowprops=dict(arrowstyle="->", color="#E11D48", alpha=0.55, lw=1.2))

    label_nodes = {
        "H1_hESC_Control": "H1 hESC",
        "Embryo_NeuralCrest": "Neural Crest",
        "Embryo_Forelimb_Mesenchyme": "Forelimb Mes.",
        "Fetal_Kidney_Podocyte": "Kidney Podocyte",
        "Embryo_Female_GermCell": "Female Germ",
        "Embryo_Male_GermCell": "Male Germ",
        "Cao_Fetal_Heart_All": "Fetal Heart",
        "Cao_Fetal_Telencephalon_GlutNeuron": "Fetal Brain",
        "Cao_Fetal_Liver_All": "Fetal Liver",
        "H1+DOT1L_KD": "DOT1L KD",
        "H1+PRDM14_KD": "PRDM14 KD",
        "H1+KDM1A_KD": "KDM1A KD",
    }
    for _, row in pca_df[pca_df["node"].isin(label_nodes)].iterrows():
        ax.text(row["pc1"] + 0.9, row["pc2"] + 0.8, label_nodes[row["node"]], fontsize=8, fontweight="bold", color="#1E293B")

    ax.axhline(0, color="#CBD5E1", lw=0.8, ls="--")
    ax.axvline(0, color="#CBD5E1", lw=0.8, ls="--")
    ax.set_xlabel("PC1 (32.13% variance explained)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("PC2 (19.33% variance explained)", fontsize=9.5, fontweight="bold")
    ax.set_title("2D Developmental PCA Manifold & H1 CRISPRi Trajectory Shifts (51.46% Total Variance)", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.8, loc="upper left")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig2 = FIG_DIR / "fig2_pca_manifold.png"
    fig.savefig(fig2, dpi=300)
    plt.close(fig)

    # --- Fig 3: Developmental Gene-Program Heatmap ---
    prog_cols = [c for c in prog_df.columns if c not in ("perturbation", "context")]
    mat = prog_df[prog_cols].to_numpy()
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=300)
    vmax = max(0.38, float(np.abs(mat).max()))
    im = ax.imshow(mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    # Note: RdBu has red negative, blue positive -> clean diverging scientific scale
    ax.set_xticks(np.arange(len(prog_cols)))
    ax.set_xticklabels([c.replace("_", "\n") for c in prog_cols], fontsize=8.5, fontweight="bold")
    ax.set_yticks(np.arange(len(prog_df)))
    ax.set_yticklabels([f"{r.perturbation} ({r.context})" for r in prog_df.itertuples()], fontsize=8.5, fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "white" if abs(val) > 0.18 else "#0F172A"
            ax.text(j, i, f"{val:+.3f}", ha="center", va="center", fontsize=7.5, color=txt_col, fontweight="bold")
    cbar = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("Mean Δlog1p Expression Shift", fontsize=8.5)
    ax.set_title("H1 hESC Knockdown Impacts Across 7 Curated Developmental Gene Programs", fontsize=10.8, fontweight="bold", pad=10)
    plt.tight_layout()
    fig3 = FIG_DIR / "fig3_program_heatmap.png"
    fig.savefig(fig3, dpi=300)
    plt.close(fig)

    # --- Fig 4: Held-Out ARC_H1_VAL Benchmark + Per-Gene Jump ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=300)
    methods = [
        "Mean Shift\n(Non-Oracle)",
        "STRING-KG Ridge\n(Non-Oracle)",
        "STRING + CG VCC\nDec (Non-Oracle)",
        "STRING + Unpen.\nMLP (Non-Oracle)",
        "Oracle Ranks +\nCG VCC Dec",
        "Oracle Ranks +\nCalibrated MLP",
    ]
    vals = [
        float(e2e_df["mean_shift_pearson"].mean()),
        float(e2e_df["string_ridge_pearson"].mean()),
        float(e2e_df["string_plus_cg_vcc_dec_pearson"].mean()),
        float(e2e_df["string_plus_cal_mlp_pearson"].mean()),
        float(oracle_df["cellgemma_dec_oracle_pearson"].mean()),
        float(oracle_df["custom_mlp_oracle_pearson"].mean()),
    ]
    cols = ["#64748B", "#0D9488", "#2563EB", "#E11D48", "#3B82F6", "#D97706"]
    y1 = np.arange(len(methods))
    ax1.barh(y1, vals, color=cols, height=0.62)
    for i, v in enumerate(vals):
        ax1.text(v + 0.01, i, f"{v:.4f}", va="center", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(methods, fontsize=8.2)
    ax1.set_xlim(0, 0.59)
    ax1.set_xlabel("Mean Pearson Δ (44 Held-Out ARC_H1_VAL)", fontsize=8.5, fontweight="bold")
    ax1.set_title("A. Aggregate Benchmark Comparison", fontsize=10, fontweight="bold")
    ax1.grid(axis="x", ls="--", alpha=0.35)
    ax1.invert_yaxis()

    spot_genes = ["DOT1L", "SMARCB1", "PAXIP1", "EHMT1", "STRAP", "SUPV3L1"]
    sub_o = oracle_df[oracle_df["perturbation"].isin(spot_genes)].set_index("perturbation").loc[spot_genes]
    x2 = np.arange(len(spot_genes))
    w = 0.25
    ax2.bar(x2 - w, sub_o["mean_shift_pearson"], width=w, color="#64748B", label="Mean Shift")
    ax2.bar(x2, sub_o["cellgemma_dec_oracle_pearson"], width=w, color="#2563EB", label="Pretrained VCC Dec")
    ax2.bar(x2 + w, sub_o["custom_mlp_oracle_pearson"], width=w, color="#0D9488", label="Calibrated ARC_H1 MLP")
    ax2.axhline(0, color="#94A3B8", lw=0.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(spot_genes, fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("Pearson Δ", fontsize=8.5, fontweight="bold")
    ax2.set_title("B. Per-Gene Reconstruction Uplift", fontsize=10, fontweight="bold")
    ax2.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.8, loc="upper right")
    ax2.grid(axis="y", ls="--", alpha=0.35)

    plt.tight_layout()
    fig4 = FIG_DIR / "fig4_benchmarks.png"
    fig.savefig(fig4, dpi=300)
    plt.close(fig)

    return {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4}


def add_header(slide, title: str, subtitle: str, slide_num: int, total_slides: int = 11) -> None:
    # Background
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = BG_LIGHT
    bg.line.fill.background()

    # Top Navy Banner
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Teal Accent Strip
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.05), Inches(13.333), Inches(0.06))
    strip.fill.solid()
    strip.fill.fore_color.rgb = TEAL
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.14), Inches(11.6), Inches(0.85))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = title
    p1.font.size = Pt(22)
    p1.font.bold = True
    p1.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = subtitle
    p2.font.size = Pt(11.5)
    p2.font.color.rgb = RGBColor(148, 226, 213)

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(12.23), Inches(0.3))
    fp = ft.text_frame.paragraphs[0]
    fp.text = f"Project 1: CellGemma Developmental Trajectory Modeling  |  github.com/ashwini25177/cellgemma-embryo-dev  |  Slide {slide_num} / {total_slides}"
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = TEXT_MUTED


def add_card(slide, left: float, top: float, width: float, height: float, accent_rgb: RGBColor | None = None, fill_rgb: RGBColor = WHITE):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.02
    card.fill.solid()
    card.fill.fore_color.rgb = fill_rgb
    card.line.color.rgb = BORDER
    card.line.width = Pt(1)
    if accent_rgb is not None:
        acc = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.08), Inches(height))
        acc.fill.solid()
        acc.fill.fore_color.rgb = accent_rgb
        acc.line.fill.background()
    return card


def add_bullets(slide, left: float, top: float, width: float, height: float, heading: str, bullets: list[str], heading_color: RGBColor = NAVY, body_pt: int = 12):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.size = Pt(14.5)
    p0.font.bold = True
    p0.font.color.rgb = heading_color
    p0.space_after = Pt(6)
    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.size = Pt(body_pt)
        p.font.color.rgb = TEXT_DARK
        p.space_after = Pt(5)


def style_table(table, header_bg: RGBColor = SLATE_DARK, font_pt: int = 10.5):
    for r_idx, row in enumerate(table.rows):
        for c_idx, cell in enumerate(row.cells):
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = header_bg
            else:
                cell.fill.fore_color.rgb = WHITE if r_idx % 2 == 1 else RGBColor(241, 245, 249)
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(font_pt)
                p.font.bold = (r_idx == 0 or c_idx == 0)
                p.font.color.rgb = WHITE if r_idx == 0 else TEXT_DARK


def add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def build_pptx(figs: dict[str, Path], audit: dict, drivers_df: pd.DataFrame) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # SLIDE 1: Title Slide
    s1 = prs.slides.add_slide(blank)
    bg1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg1.fill.solid()
    bg1.fill.fore_color.rgb = NAVY
    bg1.line.fill.background()

    accent_band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    accent_band.fill.solid()
    accent_band.fill.fore_color.rgb = TEAL
    accent_band.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.95), Inches(1.25), Inches(11.4), Inches(3.6))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "PROJECT 1  |  COMPUTATIONAL GENOMICS & VIRTUAL CELL RESEARCH"
    p.font.size = Pt(12)
    p.font.bold = True
    p.font.color.rgb = RGBColor(94, 234, 212)
    p.space_after = Pt(14)

    p2 = tf.add_paragraph()
    p2.text = "In Silico Perturbation Modeling of Human Embryonic & Organ Developmental Trajectories Beyond H1 hESCs"
    p2.font.size = Pt(31)
    p2.font.bold = True
    p2.font.color.rgb = WHITE
    p2.space_after = Pt(16)

    p3 = tf.add_paragraph()
    p3.text = "Bridging Google DeepMind CellGemma & Arc Institute Virtual Cell Challenge 2025 with 1.28 Million Primary Human Embryonic & Fetal Organ Single Cells"
    p3.font.size = Pt(16)
    p3.font.color.rgb = RGBColor(203, 213, 225)

    # 4 KPI pills on title slide
    kpis = [
        ("1,279,819", "Developmental Cells\n8 CZ CELLxGENE Atlases"),
        ("10,956", "Universal HGNC Genes\nShared Across All 10 Sets"),
        ("0.1479 vs 0.1379", "Non-Oracle STRING-KG\nBeats Mean Shift Baseline"),
        ("0.5006 vs 0.2474", "Calibrated MLP Ceiling\n2x Shipped VCC Decoder"),
    ]
    for i, (val, lbl) in enumerate(kpis):
        x = 0.95 + i * 2.95
        box = add_card(s1, x, 4.95, 2.7, 1.45, accent_rgb=TEAL, fill_rgb=SLATE_DARK)
        kt = s1.shapes.add_textbox(Inches(x + 0.18), Inches(5.1), Inches(2.4), Inches(1.2))
        ktf = kt.text_frame
        ktf.word_wrap = True
        kp1 = ktf.paragraphs[0]
        kp1.text = val
        kp1.font.size = Pt(20)
        kp1.font.bold = True
        kp1.font.color.rgb = RGBColor(94, 234, 212)
        kp2 = ktf.add_paragraph()
        kp2.text = lbl
        kp2.font.size = Pt(10.5)
        kp2.font.color.rgb = RGBColor(226, 232, 240)

    ft1 = s1.shapes.add_textbox(Inches(0.95), Inches(6.8), Inches(11.4), Inches(0.4))
    fp1 = ft1.text_frame.paragraphs[0]
    fp1.text = "Author: Ashwini S. G. (github.com/ashwini25177/cellgemma-embryo-dev)  |  December 2026"
    fp1.font.size = Pt(11)
    fp1.font.color.rgb = RGBColor(148, 163, 184)
    add_notes(s1, "Title slide introducing Project 1: extending CellGemma + Arc Institute VCC H1 hESC CRISPRi perturbations onto 1.28M primary human embryonic and fetal organ cells.")

    # SLIDE 2: Background & Gap (Previous Study)
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "1. Background & Research Gap (Previous Study Baseline)", "Google DeepMind CellGemma & Arc Institute Virtual Cell Challenge (VCC 2025)", 2)
    add_card(s2, 0.55, 1.35, 6.0, 5.5, accent_rgb=BLUE)
    add_bullets(s2, 0.78, 1.5, 5.55, 5.2, "What the Previous Study Built (CellGemma)", [
        "Built on Gemma 4 E4B (4.5B effective / 8B total params) with a 282K gene-native tokenizer (19,881 HGNC coding gene tokens).",
        "Stage 1 Pre-training: 445.7M unperturbed cells across CZ CELLxGENE/HCA (45%), scBaseCount (45%, 24 species), and WikiCrow (10%).",
        "Stage 2 Perturbations: 10 datasets (119.4M profiles) spanning Tahoe-100M, SciPlex 3, L1000, EmeraldBay, Replogle/Norman, Parse/Dong PBMCs, and TISCH2.",
        "Outputs ranked residual DEGs (+GENE / -GENE) decoded by lightweight 3-layer ExpressionDecoder MLPs trained with asymmetric alpha=50 loss.",
    ], heading_color=BLUE, body_pt=12.5)

    add_card(s2, 6.8, 1.35, 5.98, 5.5, accent_rgb=ROSE)
    add_bullets(s2, 7.03, 1.5, 5.55, 5.2, "Critical Gaps Blocking Developmental Biology", [
        "Cancer & PBMC Bias: Stage-2 fine-tuning is heavily dominated by immortalized tumor cell lines and adult immune cells.",
        "Pluri-Only Perturbations: VCC 2025 (H1 hESCs, Pearson delta 0.16 vs 0.11 Mean Shift) is the ONLY developmental perturbation benchmark.",
        "Zero Post-Implantation Perturbation Mapping: No bridge exists between H1 CRISPRi shifts and fetal organogenesis (limb, neural crest, kidney, lung, brain).",
        "Missing Control & Assay Lock: Shipped controls_sample.json omits H1 (vcc) controls, and decoders/vcc/ does not transfer across normalization scales.",
    ], heading_color=ROSE, body_pt=12.5)
    add_notes(s2, "Previous study analysis highlighting CellGemma's Gemma 4 E4B architecture and its explicit limitation in non-cancer developmental tissues.")

    # SLIDE 3: Comparative Overview Matrix
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "2. Comparative Study Design: Previous Study vs. Our Study", "Direct structural and quantitative advances introduced in Project 1", 3)
    tbl3 = s3.shapes.add_table(6, 4, Inches(0.55), Inches(1.38), Inches(12.23), Inches(5.4)).table
    tbl3.columns[0].width = Inches(2.2)
    tbl3.columns[1].width = Inches(3.5)
    tbl3.columns[2].width = Inches(3.6)
    tbl3.columns[3].width = Inches(2.93)
    rows3 = [
        ["Study Dimension", "Previous Study (CellGemma + VCC)", "Our Study (Project 1)", "Scientific Gain"],
        ["Developmental Scope", "Unlabeled Stage-1 atlases; Stage-2 stops at pluripotent H1 hESCs.", "30 post-implantation lineages across 8 atlases (1.28M cells, CS15–22 wpf).", "Maps pluripotent knockdowns directly onto fetal organs."],
        ["Gene Vocabulary", "18,080 VCC genes vs. variable raw atlas features (22.8k–45.7k).", "10,956 universal HGNC coding genes shared across all 10 datasets.", "Eliminates non-coding denominator drift across assays."],
        ["H1 Control Baseline", "Shipped controls_sample.json only has tahoe (A549) & k562.", "Aligned 38,176 H1 non-targeting controls from PIE_arc_vcc_25.", "Enables exact H1-to-lineage divergence & Stage-1 prompts."],
        ["Non-Oracle Modeling", "Requires 8B GPU LLM (15.46 GB BF16 weights) for inference.", "CPU-fast 48D STRING-KG Ridge beats Mean Shift (0.1479 vs 0.1379).", "Delivers 0.1041 Overlap@50 (+36% rel.) on 44 unseen KDs."],
        ["Stage-2 Calibration", "Pretrained decoders/vcc/ reaches 0.2474 oracle Pearson delta.", "ARC_H1-calibrated MLP reaches 0.5006 oracle Pearson delta.", "Reveals 2x normalization gain & alpha=50 noise guard."],
    ]
    for r_i, row_vals in enumerate(rows3):
        for c_i, val in enumerate(row_vals):
            tbl3.cell(r_i, c_i).text = val
    style_table(tbl3, header_bg=NAVY, font_pt=11)
    add_notes(s3, "Side-by-side matrix comparing the original CellGemma+VCC baseline with our Project 1 developmental extension.")

    # SLIDE 4: Data Corpus
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "3. Multi-Atlas Developmental & Perturbation Data Corpus", "8.047 GB verified locally across 8 CZ CELLxGENE atlases, PIE_arc_vcc_25, and CellGemma VCC", 4)
    tbl4 = s4.shapes.add_table(10, 5, Inches(0.55), Inches(1.32), Inches(12.23), Inches(5.55)).table
    tbl4.columns[0].width = Inches(4.0)
    tbl4.columns[1].width = Inches(1.5)
    tbl4.columns[2].width = Inches(1.5)
    tbl4.columns[3].width = Inches(1.8)
    tbl4.columns[4].width = Inches(3.43)
    headers4 = ["Dataset Source", "Cells / Rows", "Size (MB)", "CellGemma / PIE Overlap", "Developmental Stage & Tissue Scope"]
    for c_i, h_txt in enumerate(headers4):
        tbl4.cell(0, c_i).text = h_txt
    atlas_rows = [
        ["Cao et al. Fetal Atlas (1M subset)", "1,001,288", "4,712.9", "87.1% / 90.0%", "10–18 wpf across 15 human fetal organs (sci-RNA-seq3)"],
        ["Human Embryonic Limb Atlas", "125,955", "1,510.1", "91.4% / 99.4%", "CS15–CS23, 9–10 wpf; forelimb & hindlimb lineages"],
        ["Human Fetal Lung Atlas", "71,752", "897.2", "94.0% / 99.5%", "CS16–22 wpf; epithelium, fibroblasts, multiciliated"],
        ["Human Embryonic Male Gonad", "31,749", "362.0", "97.5% / 99.7%", "CS19, 9–18 wpf; germ cells, Sertoli, epididymis"],
        ["Human Embryonic Female Gonad", "21,049", "273.1", "92.6% / 99.7%", "CS16, 9–18 wpf; germ cells, pre-granulosa, mesonephros"],
        ["Human Fetal Kidney Atlas", "12,275", "116.7", "87.8% / 98.7%", "CS19, 9–16 wpf; podocytes, nephron tubules, stroma"],
        ["Embryonic Meninges Neural", "9,286", "71.2", "97.5% / 99.7%", "5–13 pcw (CS16–23); neural progenitors, radial glia"],
        ["Embryonic Meninges Neural Crest", "6,465", "45.7", "97.5% / 99.7%", "5–13 pcw (CS16–23); neural crest & Schwann precursors"],
        ["Arc PIE_arc_vcc_25 (H1 CRISPRi)", "297,028", "120.0", "100% Reference", "190 H1 hESC knockdowns (146 train + 44 unseen val)"],
    ]
    for r_i, vals4 in enumerate(atlas_rows, start=1):
        for c_i, val in enumerate(vals4):
            tbl4.cell(r_i, c_i).text = val
    style_table(tbl4, header_bg=SLATE_DARK, font_pt=10)
    add_notes(s4, "Exact breakdown of all 8 developmental atlases plus Arc Institute PIE_arc_vcc_25 verified with HDF5/Parquet/SHA-256 checksums.")

    # SLIDE 5: Methodology Pipeline
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "4. Methodology: 5-Stage Computational & Harmonization Pipeline", "Reproducible local Python 3.11 + pure-NumPy safetensors architecture tailored for 8 GB RAM", 5)
    steps_data = [
        ("1. UMI Audit", "Detected raw counts in .X (meninges) vs .raw.X (other 6 atlases) to prevent double-logging.", BLUE),
        ("2. Gene Sync", "Aligned 10,956 shared HGNC genes & fixed missing H1 control from PIE ctrl_means.npy.", TEAL),
        ("3. Cell Sentences", "Sampled 300 cells/lineage via sparse HDF5 CSR; CP10k + log1p + 240 STRING KG prompts.", BLUE),
        ("4. Fate Modeling", "Built 190 x 30 perturbation-to-lineage matrix, 2D PCA manifold & 7 gene-program scores.", AMBER),
        ("5. Decoder Eval", "Trained 48D STRING-KG Ridge & calibrated MLP vs shipped decoders/vcc/ on 44 VAL KDs.", TEAL),
    ]
    for idx, (st_t, st_d, col) in enumerate(steps_data):
        x = 0.55 + idx * 2.5
        add_card(s5, x, 1.55, 2.32, 2.5, accent_rgb=col)
        tb5 = s5.shapes.add_textbox(Inches(x + 0.16), Inches(1.7), Inches(2.05), Inches(2.2))
        tf5 = tb5.text_frame
        tf5.word_wrap = True
        p5 = tf5.paragraphs[0]
        p5.text = st_t
        p5.font.size = Pt(14)
        p5.font.bold = True
        p5.font.color.rgb = col
        p5.space_after = Pt(8)
        p5b = tf5.add_paragraph()
        p5b.text = st_d
        p5b.font.size = Pt(11)
        p5b.font.color.rgb = TEXT_DARK

    add_card(s5, 0.55, 4.35, 12.23, 2.45, accent_rgb=NAVY, fill_rgb=WHITE)
    add_bullets(s5, 0.8, 4.5, 11.75, 2.2, "Key Engineering Contributions Enabling CPU & Colab Reproducibility", [
        "Pure-NumPy ExpressionDecoderNumPy (safetensors.numpy): Exact BatchNorm1d + 3-layer ReLU + exponential non-negative clamp reproducing CellGemma Stage-2 without CUDA or torch shm.dll dependencies.",
        "Memory-Safe Sparse HDF5 Pseudobulking: Sums CSR indptr/indices/data slices directly from the 4.6 GB Cao 1M atlas in <0.5s per lineage using <100 MB RAM.",
        "Colab Stage-1 Bridge: Emitted 240 developmental perturbation prompts (developmental_perturbation_prompts.jsonl) paired with project1_cellgemma_colab_eval.ipynb for GPU execution.",
    ], heading_color=NAVY, body_pt=11.5)
    add_notes(s5, "5-stage computational methodology and systems engineering choices.")

    # SLIDE 6: Result 1 - Normalization & Markers
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "5. Result 1: Cross-Assay Coding-Gene Normalization & Marker Switching", "Protein-coding subsetting before CP10k improves top-1,000 CellGemma cell-sentence overlap across all assays", 6)
    add_card(s6, 0.55, 1.35, 7.6, 5.45)
    s6.shapes.add_picture(str(figs["fig1"]), Inches(0.68), Inches(1.5), width=Inches(7.34))
    add_card(s6, 8.35, 1.35, 4.43, 5.45, accent_rgb=TEAL)
    add_bullets(s6, 8.58, 1.5, 4.05, 5.15, "Key Biological & Technical Findings", [
        "Consistent Jaccard Uplift: Restricting CP10k denominator to 10,956 shared coding genes raises top-1k Jaccard vs. H1 across every lineage (Female Germ 0.2315 -> 0.2587; Neural Crest 0.2165 -> 0.2300).",
        "Pluripotency Exit: POU5F1 peaks in H1 hESCs (3.469), persists in Female/Male Germ Cells (1.944 / 1.062), and shuts off (0.000) across somatic organs.",
        "Lineage Activation: Neural Progenitors/Radial Glia upregulate SOX2 (1.535–1.581), while Neural Crest & Schwann Precursors activate SOX10 (0.444–0.887).",
    ], heading_color=TEAL, body_pt=11.5)
    add_notes(s6, "Demonstrates why subsetting raw counts to protein-coding shared genes prior to CP10k matters across 10x and sci-RNA-seq3.")

    # SLIDE 7: Result 2 - PCA Manifold
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "6. Result 2: 2D Developmental PCA Manifold & Perturbation Vectors", "51.46% transcriptional variance captured across 30 embryonic/fetal lineages and perturbed H1 states", 7)
    add_card(s7, 0.55, 1.35, 7.9, 5.45)
    s7.shapes.add_picture(str(figs["fig2"]), Inches(0.68), Inches(1.45), width=Inches(7.62))
    add_card(s7, 8.65, 1.35, 4.13, 5.45, accent_rgb=ROSE)
    add_bullets(s7, 8.88, 1.5, 3.75, 5.15, "Manifold Geometry Insights", [
        "PC1 (32.13%): Separates sci-RNA-seq3 late fetal organs (Telencephalon, Heart, Liver at PC1 -16 to -46) from 10x early embryonic tissues.",
        "PC2 (19.33%): Resolves embryonic male gonadal clusters (+48 to +51) from neural crest/progenitor ectoderm (-8 to -10).",
        "CRISPRi Fate Vectors: DOT1L, PRDM14, KDM1A, and SMARCA4 knockdowns launch outward trajectories from H1_hESC_Control toward differentiated somatic space.",
        "Anti-Differentiation: SMARCB1, CALM3, and SH3BP4 remain anchored near pluripotent H1.",
    ], heading_color=ROSE, body_pt=11.5)
    add_notes(s7, "2D PCA manifold visualizing H1 control, 30 organ lineages, and perturbed H1 endpoints.")

    # SLIDE 8: Result 3 - Gene Program Heatmap
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "7. Result 3: Chromatin & TF Knockdowns Rewire Developmental Programs", "Mean Δlog1p expression shifts across 7 curated embryonic and fetal organ gene modules", 8)
    add_card(s8, 0.55, 1.35, 8.15, 5.45)
    s8.shapes.add_picture(str(figs["fig3"]), Inches(0.66), Inches(1.52), width=Inches(7.92))
    add_card(s8, 8.9, 1.35, 3.88, 5.45, accent_rgb=AMBER)
    add_bullets(s8, 9.12, 1.5, 3.5, 5.15, "Program-Level Mechanisms", [
        "PRDM14 KD: Sharpest pluripotency collapse (-0.3785) & lung drop (-0.2707), coupled with strong Limb Mesoderm (+0.1949) & Neuroectoderm (+0.0605) induction.",
        "DOT1L KD: Suppresses Pluripotency (-0.2633) and Renal Nephrogenesis (-0.2467, e.g. PODXL) while activating Neuroectoderm (+0.1012).",
        "SOX2 KD: Collapses Pluripotency (-0.2772) and lifts Lung Endoderm (+0.0822).",
        "KDM1A KD: Activates Neural Crest EMT (+0.0502) & Germ Cell (+0.0553).",
        "SMARCB1 KD: Uniquely increases Pluripotency (+0.1635) & blocks Neuroectoderm (-0.0798).",
    ], heading_color=AMBER, body_pt=11)
    add_notes(s8, "Heatmap of curated pluripotency and organogenesis gene programs across chromatin and TF CRISPRi knockdowns.")

    # SLIDE 9: Result 4 - Lineage Drivers Table
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "8. Result 4: Top Lineage Fate-Activating & Repressing Regulators", "Pearson alignment between 190 H1 CRISPRi perturbations and (Lineage - H1) across 12,286 genes", 9)
    tbl9 = s9.shapes.add_table(10, 3, Inches(0.55), Inches(1.38), Inches(12.23), Inches(5.45)).table
    tbl9.columns[0].width = Inches(3.2)
    tbl9.columns[1].width = Inches(4.7)
    tbl9.columns[2].width = Inches(4.33)
    tbl9.cell(0, 0).text = "Embryonic / Fetal Organ Lineage"
    tbl9.cell(0, 1).text = "Top Fate-Activating Knockdowns (Pearson r)"
    tbl9.cell(0, 2).text = "Top Pluripotency-Retaining / Repressing KDs"
    pick_lins = [
        "Embryo_NeuralCrest",
        "Embryo_SchwannPrecursor",
        "Embryo_NeuralProgenitor",
        "Embryo_Forelimb_Mesenchyme",
        "Embryo_Female_GermCell",
        "Fetal_Kidney_Interstitial",
        "Fetal_Lung_Fibroblast",
        "Cao_Fetal_Telencephalon_GlutNeuron",
        "Cao_Fetal_Heart_All",
    ]
    sub_d = drivers_df.set_index("lineage_id").loc[pick_lins].reset_index()
    for r_i, row in enumerate(sub_d.itertuples(), start=1):
        tbl9.cell(r_i, 0).text = row.lineage_id
        tbl9.cell(r_i, 1).text = row.top_activating_kds
        tbl9.cell(r_i, 2).text = row.top_repressing_kds
    style_table(tbl9, header_bg=TEAL, font_pt=10)
    add_notes(s9, "Summary of top fate-activating vs repressing CRISPRi targets across 9 representative embryonic and fetal organ lineages.")

    # SLIDE 10: Result 5 - Non-Oracle & Decoder Calibration Benchmark
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "9. Result 5: Non-Oracle STRING-KG & Stage-2 Decoder Benchmarks", "Evaluated zero-shot on 44 unseen ARC_H1_VAL H1 hESC perturbations", 10)
    add_card(s10, 0.55, 1.35, 12.23, 4.1)
    s10.shapes.add_picture(str(figs["fig4"]), Inches(1.15), Inches(1.42), width=Inches(11.0))

    add_card(s10, 0.55, 5.6, 5.95, 1.35, accent_rgb=TEAL)
    add_bullets(s10, 0.75, 5.66, 5.6, 1.25, "Non-Oracle Prediction (Zero Test Leakage)", [
        "48D STRING-KG Ridge reaches 0.1479 Pearson Δ (Overlap@50 = 0.1041; DirAcc@100 = 63.3%), beating Mean Shift (0.1379; Overlap@50 = 0.0764).",
    ], heading_color=TEAL, body_pt=10.5)

    add_card(s10, 6.75, 5.6, 6.03, 1.35, accent_rgb=AMBER)
    add_bullets(s10, 6.95, 5.66, 5.7, 1.25, "Why CellGemma's α=50 Loss Matters", [
        "Calibrated MLP doubles oracle ceiling (0.2474 -> 0.5006; DOT1L 0.7439, SMARCB1 0.6387), while CellGemma's α=50 decoder (0.1271) resists noisy rank blow-up (0.0606).",
    ], heading_color=AMBER, body_pt=10.5)
    add_notes(s10, "Crucial methodological discovery explaining both the 2x oracle calibration gain and why CellGemma's asymmetric loss prevents hallucination on noisy ranks.")

    # SLIDE 11: Conclusions & Next Steps (Project 2)
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "10. Conclusions, Reproducibility & Transition to Project 2", "Deliverables live on GitHub and ready for Google Colab Stage-1 GPU scaling", 11)
    add_card(s11, 0.55, 1.4, 6.0, 5.35, accent_rgb=TEAL)
    add_bullets(s11, 0.78, 1.55, 5.55, 5.05, "Key Conclusions from Project 1", [
        "Unified 1.28M developmental cells across 8 atlases with 190 H1 CRISPRi knockdowns over 10,956 universal HGNC genes.",
        "Proved coding-only CP10k normalization boosts cross-assay alignment between H1 hESCs, 10x embryos, and sci-RNA-seq3 fetal organs.",
        "Mapped chromatin fate switches: DOT1L, PRDM14, SOX2, and KDM1A drive somatic lineages, while SMARCB1 retains pluripotency.",
        "Quantified both ends of CellGemma's Stage-2 ExpressionDecoder: normalization calibration doubles oracle fidelity (0.5006), while alpha=50 stabilizes noisy Stage-1 predictions.",
    ], heading_color=TEAL, body_pt=12)

    add_card(s11, 6.8, 1.4, 5.98, 5.35, accent_rgb=NAVY)
    add_bullets(s11, 7.03, 1.55, 5.55, 5.05, "Artifacts & Next: Project 2", [
        "GitHub Repo: github.com/ashwini25177/cellgemma-embryo-dev (main branch, 32 files, reproducible scripts & uv.lock).",
        "Interactive Tools: 5-tab Comparative Study Web App + 11-slide Interactive Deck + Google Colab Stage-1 Notebook (240 developmental prompts).",
        "Up Next — Project 2: Transferring Virtual Cell Perturbation Decoders from Immortalized Cancer Lines (Tahoe / SciPlex / K562) to Healthy Primary Human Tissues & Organoids (Lung Organoids + Parse 10M PBMCs).",
    ], heading_color=NAVY, body_pt=12)
    add_notes(s11, "Wrap-up slide summarizing Project 1 deliverables and introducing Project 2.")

    out_pptx = OUTPUT_DIR / "Project1_CellGemma_Developmental_Perturbations.pptx"
    prs.save(str(out_pptx))
    return out_pptx


def build_interactive_html_slides(figs: dict[str, Path], audit: dict, drivers_df: pd.DataFrame) -> Path:
    import base64

    b64 = {k: base64.b64encode(p.read_bytes()).decode("ascii") for k, p in figs.items()}
    pick_lins = [
        "Embryo_NeuralCrest", "Embryo_SchwannPrecursor", "Embryo_NeuralProgenitor",
        "Embryo_Forelimb_Mesenchyme", "Embryo_Female_GermCell", "Fetal_Kidney_Interstitial",
        "Fetal_Lung_Fibroblast", "Cao_Fetal_Telencephalon_GlutNeuron", "Cao_Fetal_Heart_All",
    ]
    sub_d = drivers_df.set_index("lineage_id").loc[pick_lins].reset_index()
    driver_rows_html = "".join(
        f"<tr><td><b>{r.lineage_id}</b></td><td class='pos'>{r.top_activating_kds}</td><td class='neg'>{r.top_repressing_kds}</td></tr>"
        for r in sub_d.itertuples()
    )
    atlas_rows_html = "".join(
        f"<tr><td><b>{a['file'].replace('.h5ad','')}</b></td><td>{a['n_cells']:,}</td><td>{a['size_mb']} MB</td><td>{a['overlap_cellgemma_pct']}% / {a['overlap_pie_vcc_pct']}%</td><td>{', '.join(list(a['top_development_stages'].keys())[:3])}</td></tr>"
        for a in audit["developmental_atlases"]
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Project 1 — Interactive Research Presentation</title>
<style>
  :root {{
    --navy:#0B132B; --slate:#1C2541; --teal:#0D9488; --teal2:#5EEAD4;
    --blue:#2563EB; --rose:#E11D48; --amber:#D97706; --bg:#0F172A; --card:#FFFFFF; --text:#0F172A; --muted:#475569;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:Inter,"Segoe UI",system-ui,sans-serif; background:#090F1E; color:#F8FAFC; height:100vh; display:flex; flex-direction:column; overflow:hidden; }}
  .topbar {{ background:#0B132B; border-bottom:2px solid var(--teal); padding:10px 20px; display:flex; align-items:center; justify-content:space-between; gap:12px; }}
  .brand {{ font-weight:700; font-size:13px; color:var(--teal2); letter-spacing:.04em; }}
  .nav {{ display:flex; align-items:center; gap:8px; }}
  .btn {{ background:#1C2541; color:#F8FAFC; border:1px solid #334155; border-radius:8px; padding:6px 12px; font-size:12.5px; font-weight:600; cursor:pointer; }}
  .btn:hover {{ border-color:var(--teal2); color:var(--teal2); }}
  .stage {{ flex:1; display:flex; align-items:center; justify-content:center; padding:18px; overflow:hidden; }}
  .slide {{ display:none; width:min(1220px, 96vw); aspect-ratio:16 / 9; max-height:calc(100vh - 115px); background:#F8FAFC; color:var(--text); border-radius:14px; overflow:hidden; box-shadow:0 24px 60px rgba(0,0,0,.55); position:relative; flex-direction:column; }}
  .slide.active {{ display:flex; }}
  .slide.hero {{ background:linear-gradient(135deg,#0B132B 0%,#162347 100%); color:#F8FAFC; border-left:14px solid var(--teal); padding:44px 54px; justify-content:space-between; }}
  .s-hdr {{ background:var(--navy); color:#fff; padding:16px 30px; border-bottom:4px solid var(--teal); }}
  .s-hdr h2 {{ margin:0; font-size:22px; }}
  .s-hdr p {{ margin:3px 0 0; font-size:12.5px; color:#99F6E4; }}
  .s-body {{ flex:1; padding:20px 28px; overflow:auto; display:grid; gap:16px; }}
  .two-col {{ grid-template-columns:1fr 1fr; }}
  .wide-left {{ grid-template-columns:1.55fr 1fr; }}
  .wide-right {{ grid-template-columns:1.6fr 1fr; }}
  .card {{ background:#fff; border:1px solid #CBD5E1; border-radius:12px; padding:16px 18px; box-shadow:0 2px 8px rgba(15,23,42,.04); }}
  .b-blue {{ border-left:5px solid var(--blue); }} .b-teal {{ border-left:5px solid var(--teal); }} .b-rose {{ border-left:5px solid var(--rose); }} .b-amber {{ border-left:5px solid var(--amber); }}
  .card h3 {{ margin:0 0 8px; font-size:15px; color:var(--navy); }}
  .card ul {{ margin:0; padding-left:18px; font-size:13px; line-height:1.5; }}
  .card li {{ margin-bottom:6px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; }}
  .kpi {{ background:var(--slate); border:1px solid #334155; border-left:4px solid var(--teal2); border-radius:10px; padding:14px; }}
  .kpi .v {{ font-size:21px; font-weight:800; color:var(--teal2); }}
  .kpi .l {{ font-size:11.5px; color:#CBD5E1; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; font-size:11.8px; }}
  th, td {{ padding:7px 9px; border-bottom:1px solid #E2E8F0; text-align:left; }}
  th {{ background:#0B132B; color:#fff; font-weight:600; }}
  tr:nth-child(even) td {{ background:#F1F5F9; }}
  .pos {{ color:#0F766E; font-weight:600; }} .neg {{ color:#BE123C; font-weight:600; }}
  img.fig {{ width:100%; height:auto; max-height:430px; object-fit:contain; border-radius:8px; }}
  .s-ftr {{ padding:7px 28px; font-size:11px; color:var(--muted); border-top:1px solid #E2E8F0; display:flex; justify-content:space-between; background:#F1F5F9; }}
  .dots {{ display:flex; justify-content:center; gap:6px; padding:8px; background:#0B132B; }}
  .dot {{ width:9px; height:9px; border-radius:50%; background:#334155; cursor:pointer; border:none; padding:0; }}
  .dot.active {{ background:var(--teal2); transform:scale(1.25); }}
</style>
</head>
<body>
<div class="topbar">
  <div class="brand">PROJECT 1 · CELLGEMMA DEVELOPMENTAL PERTURBATION STUDY</div>
  <div class="nav">
    <button class="btn" id="prevBtn">← Prev</button>
    <span id="counter" style="font-size:12.5px;min-width:65px;text-align:center;">1 / 11</span>
    <button class="btn" id="nextBtn">Next →</button>
    <button class="btn" id="fsBtn">Fullscreen</button>
  </div>
</div>

<div class="stage">
  <!-- 1 -->
  <section class="slide hero active">
    <div>
      <div style="font-size:12px;font-weight:700;letter-spacing:.12em;color:var(--teal2);margin-bottom:14px;">PROJECT 1 · COMPUTATIONAL GENOMICS &amp; VIRTUAL CELL RESEARCH</div>
      <h1 style="font-size:34px;line-height:1.18;margin:0 0 16px;">In Silico Perturbation Modeling of Human Embryonic &amp; Organ Developmental Trajectories Beyond H1 hESCs</h1>
      <p style="font-size:16px;color:#CBD5E1;max-width:920px;margin:0;">Bridging Google DeepMind CellGemma &amp; Arc Institute Virtual Cell Challenge 2025 with 1.28 Million Primary Human Embryonic &amp; Fetal Organ Single Cells</p>
    </div>
    <div class="kpis">
      <div class="kpi"><div class="v">1,279,819</div><div class="l">Developmental Cells (8 Atlases)</div></div>
      <div class="kpi"><div class="v">10,956</div><div class="l">Universal Shared HGNC Genes</div></div>
      <div class="kpi"><div class="v">0.1479 vs 0.1379</div><div class="l">Non-Oracle STRING-KG vs Mean Shift</div></div>
      <div class="kpi"><div class="v">0.5006 vs 0.2474</div><div class="l">Calibrated MLP vs VCC Decoder</div></div>
    </div>
    <div style="font-size:12px;color:#94A3B8;">Ashwini S. G. (github.com/ashwini25177/cellgemma-embryo-dev) · Use ← / → arrow keys to navigate slides</div>
  </section>

  <!-- 2 -->
  <section class="slide">
    <div class="s-hdr"><h2>1. Background &amp; Research Gap (Previous Study Baseline)</h2><p>Google DeepMind CellGemma &amp; Arc Institute Virtual Cell Challenge (VCC 2025)</p></div>
    <div class="s-body two-col">
      <div class="card b-blue">
        <h3>Previous Study: CellGemma Architecture</h3>
        <ul>
          <li>Built on <b>Gemma 4 E4B</b> (4.5B effective / 8B total params) with a 282K gene-native tokenizer (19,881 HGNC coding gene tokens).</li>
          <li><b>Stage 1 Pre-training:</b> 445.7M unperturbed cells across CELLxGENE/HCA (45%), scBaseCount (45%), and WikiCrow (10%).</li>
          <li><b>Stage 2 Fine-tuning:</b> 10 perturbation datasets (Tahoe-100M, SciPlex 3, L1000, Replogle, Norman, Parse/Dong PBMCs, TISCH2).</li>
          <li>Outputs ranked residual DEGs (+GENE/-GENE) decoded by dataset-specific 3-layer ExpressionDecoder MLPs (alpha=50 loss).</li>
        </ul>
      </div>
      <div class="card b-rose">
        <h3>Critical Gaps Addressed by Project 1</h3>
        <ul>
          <li><b>Cancer &amp; PBMC Bias:</b> Stage-2 perturbations are overwhelmingly immortalized tumor lines and adult PBMCs.</li>
          <li><b>Pluri-Only Developmental Data:</b> VCC 2025 (H1 hESCs, 0.16 Pearson Δ) is the only developmental perturbation screen.</li>
          <li><b>No Post-Implantation Bridge:</b> Zero quantitative map linking H1 CRISPRi shifts to fetal organogenesis lineages.</li>
          <li><b>Control &amp; Assay Lock:</b> Shipped controls_sample.json lacks H1 (vcc) controls, and decoders/vcc/ does not generalize across normalizations.</li>
        </ul>
      </div>
    </div>
    <div class="s-ftr"><span>Project 1 · CellGemma Developmental Trajectory Study</span><span>Slide 2 / 11</span></div>
  </section>

  <!-- 3 -->
  <section class="slide">
    <div class="s-hdr"><h2>2. Comparative Overview: Previous Study vs. Our Study</h2><p>Exact structural and quantitative advances introduced in Project 1</p></div>
    <div class="s-body">
      <div class="card">
        <table>
          <thead><tr><th>Dimension</th><th>Previous Study (CellGemma + VCC)</th><th>Our Study (Project 1)</th><th>Scientific Gain</th></tr></thead>
          <tbody>
            <tr><td>Embryo / Fetal Scope</td><td>Unlabeled Stage-1 atlases; Stage-2 stops at H1 hESCs.</td><td>30 post-implantation lineages across 8 atlases (1.28M cells, CS15–22 wpf).</td><td class="pos">Connects H1 edits directly to organogenesis.</td></tr>
            <tr><td>Gene Harmonization</td><td>18,080 VCC genes vs. 22.8k–45.7k raw atlas features.</td><td>10,956 universal HGNC coding genes across all 10 datasets.</td><td class="pos">Removes non-coding denominator drift.</td></tr>
            <tr><td>H1 Control Baseline</td><td>controls_sample.json lacks vcc (H1 hESC) controls.</td><td>Aligned 38,176 H1 controls from PIE_arc_vcc_25 ctrl_means.npy.</td><td class="pos">Enables 240 developmental Stage-1 prompts.</td></tr>
            <tr><td>Non-Oracle Inference</td><td>Requires 8B GPU LLM (15.46 GB BF16 weights).</td><td>CPU-fast 48D STRING-KG Ridge (0.1479 vs 0.1379 Mean Shift).</td><td class="pos">+36% rel. Overlap@50 (0.1041 vs 0.0764).</td></tr>
            <tr><td>Stage-2 Decoder</td><td>Shipped decoders/vcc/ achieves 0.2474 oracle Pearson Δ.</td><td>ARC_H1-calibrated MLP reaches 0.5006 oracle Pearson Δ.</td><td class="pos">2x calibration gain + alpha=50 noise insight.</td></tr>
          </tbody>
        </table>
      </div>
    </div>
    <div class="s-ftr"><span>Project 1 · CellGemma Developmental Trajectory Study</span><span>Slide 3 / 11</span></div>
  </section>

  <!-- 4 -->
  <section class="slide">
    <div class="s-hdr"><h2>3. Multi-Atlas Developmental &amp; Perturbation Data Corpus</h2><p>8.047 GB verified locally across 8 CZ CELLxGENE atlases, Arc PIE_arc_vcc_25, and CellGemma VCC</p></div>
    <div class="s-body">
      <div class="card">
        <table>
          <thead><tr><th>Developmental Atlas (.h5ad)</th><th>Cells</th><th>Size</th><th>CG / PIE Overlap</th><th>Top Developmental Stages</th></tr></thead>
          <tbody>{atlas_rows_html}
          <tr><td><b>Arc PIE_arc_vcc_25 (H1 CRISPRi)</b></td><td>297,028</td><td>120 MB</td><td>100% Reference</td><td>190 H1 hESC knockdowns (146 train + 44 unseen val)</td></tr>
          </tbody>
        </table>
      </div>
    </div>
    <div class="s-ftr"><span>Project 1 · CellGemma Developmental Trajectory Study</span><span>Slide 4 / 11</span></div>
  </section>

  <!-- 5 -->
  <section class="slide">
    <div class="s-hdr"><h2>4. Methodology: 5-Stage Computational &amp; Harmonization Pipeline</h2><p>Reproducible Python 3.11 + pure-NumPy safetensors decoder + sparse HDF5 pseudobulking</p></div>
    <div class="s-body">
      <div style="display:grid;grid-template-columns:repeat(5,1fr);gap:10px;">
        <div class="card b-blue"><h3>1. UMI Audit</h3><p style="font-size:12px;">Separated raw counts in .X (meninges) vs .raw.X (other 6 atlases) to avoid double-logging.</p></div>
        <div class="card b-teal"><h3>2. Gene Sync</h3><p style="font-size:12px;">Aligned 10,956 shared HGNC genes &amp; loaded 38,176 H1 controls from PIE ctrl_means.npy.</p></div>
        <div class="card b-blue"><h3>3. Cell Sentences</h3><p style="font-size:12px;">Sampled 300 cells/lineage via sparse HDF5 CSR; CP10k + log1p + 240 STRING KG prompts.</p></div>
        <div class="card b-amber"><h3>4. Fate Modeling</h3><p style="font-size:12px;">Scored 190 x 30 perturbation-to-lineage matrix, 2D PCA manifold &amp; 7 gene programs.</p></div>
        <div class="card b-teal"><h3>5. Decoder Eval</h3><p style="font-size:12px;">Benchmarked 48D STRING-KG Ridge &amp; calibrated MLP vs shipped VCC on 44 unseen KDs.</p></div>
      </div>
      <div class="card">
        <h3>Key Engineering &amp; Reproducibility Contributions</h3>
        <ul>
          <li><b>ExpressionDecoderNumPy (safetensors.numpy):</b> Exact BatchNorm1d + 3-layer ReLU + exponential non-negative clamp reproducing Stage-2 without CUDA/torch DLL errors.</li>
          <li><b>Sparse HDF5 CSR Pseudobulking:</b> Sums 1M-cell Cao matrix slices in &lt;0.5s per lineage within 7.83 GB RAM.</li>
          <li><b>Colab Stage-1 Bridge:</b> Ready-to-run GPU notebook + 240 developmental prompts in <code>outputs/developmental_perturbation_prompts.jsonl</code>.</li>
        </ul>
      </div>
    </div>
    <div class="s-ftr"><span>Project 1 · CellGemma Developmental Trajectory Study</span><span>Slide 5 / 11</span></div>
  </section>

  <!-- 6 -->
  <section class="slide">
    <div class="s-hdr"><h2>5. Result 1: Cross-Assay Coding-Gene Normalization &amp; Marker Switching</h2><p>Coding-only CP10k increases top-1,000 CellGemma cell-sentence overlap across 10x &amp; sci-RNA-seq3</p></div>
    <div class="s-body wide-left">
      <div class="card"><img class="fig" src="data:image/png;base64,{b64['fig1']}" alt="Normalization uplift" /></div>
      <div class="card b-teal">
        <h3>Biological &amp; Technical Takeaways</h3>
        <ul>
          <li><b>Consistent Jaccard Gain:</b> Re-normalizing strictly over 10,956 common coding genes raises top-1k Jaccard vs. H1 across every lineage (Female Germ <code>0.2315 → 0.2587</code>; Neural Crest <code>0.2165 → 0.2300</code>).</li>
          <li><b>Pluripotency Shutoff:</b> <code>POU5F1</code> peaks in H1 (<code>3.469</code>), persists in Female/Male Germ Cells (<code>1.944 / 1.062</code>), and turns off (<code>0.000</code>) across somatic organs.</li>
          <li><b>Lineage Induction:</b> Neural Progenitors/Radial Glia surge <code>SOX2</code> (<code>1.535–1.581</code>); Neural Crest &amp; Schwann Precursors activate <code>SOX10</code> (<code>0.444–0.887</code>).</li>
        </ul>
      </div>
    </div>
    <div class="s-ftr"><span>Project 1 · CellGemma Developmental Trajectory Study</span><span>Slide 6 / 11</span></div>
  </section>

  <!-- 7 -->
  <section class="slide">
    <div class="s-hdr"><h2>6. Result 2: 2D Developmental PCA Manifold &amp; Perturbation Vectors</h2><p>51.46% transcriptional variance across 30 embryonic/fetal lineages and H1 CRISPRi endpoints</p></div>
    <div class="s-body wide-left">
      <div class="card"><img class="fig" src="data:image/png;base64,{b64['fig2']}" alt="PCA manifold" /></div>
      <div class="card b-rose">
        <h3>Manifold Geometry</h3>
        <ul>
          <li><b>PC1 (32.13%):</b> Separates late sci-RNA-seq3 fetal organs (Telencephalon, Heart, Liver) from 10x early embryonic lineages.</li>
          <li><b>PC2 (19.33%):</b> Resolves embryonic male gonads (+48 to +51) from ectodermal neural crest (-8 to -10).</li>
          <li><b>Trajectory Vectors:</b> <code>DOT1L</code>, <code>PRDM14</code>, and <code>KDM1A</code> knockdowns project outward from <code>H1_hESC_Control</code> toward somatic space; <code>SMARCB1</code> &amp; <code>CALM3</code> remain anchored near pluripotency.</li>
        </ul>
      </div>
    </div>
    <div class="s-ftr"><span>Project 1 · CellGemma Developmental Trajectory Study</span><span>Slide 7 / 11</span></div>
  </section>

  <!-- 8 -->
  <section class="slide">
    <div class="s-hdr"><h2>7. Result 3: Chromatin &amp; TF Knockdowns Rewire Developmental Programs</h2><p>Mean Δlog1p shifts across 7 curated embryonic and fetal organ gene modules</p></div>
    <div class="s-body wide-right">
      <div class="card"><img class="fig" src="data:image/png;base64,{b64['fig3']}" alt="Gene program heatmap" /></div>
      <div class="card b-amber">
        <h3>Program Mechanisms</h3>
        <ul>
          <li><b>PRDM14 KD:</b> Largest Pluripotency collapse (<code>-0.3785</code>) &amp; Lung drop (<code>-0.2707</code>), activating Limb Mesoderm (<code>+0.1949</code>) &amp; Neuroectoderm (<code>+0.0605</code>).</li>
          <li><b>DOT1L KD:</b> Suppresses Pluripotency (<code>-0.2633</code>) &amp; Renal Nephrogenesis (<code>-0.2467</code>) while activating Neuroectoderm (<code>+0.1012</code>).</li>
          <li><b>SOX2 KD:</b> Suppresses Pluripotency (<code>-0.2772</code>), elevates Lung Endoderm (<code>+0.0822</code>).</li>
          <li><b>SMARCB1 KD:</b> Uniquely boosts Pluripotency (<code>+0.1635</code>) &amp; blocks Neuroectoderm (<code>-0.0798</code>).</li>
        </ul>
      </div>
    </div>
    <div class="s-ftr"><span>Project 1 · CellGemma Developmental Trajectory Study</span><span>Slide 8 / 11</span></div>
  </section>

  <!-- 9 -->
  <section class="slide">
    <div class="s-hdr"><h2>8. Result 4: Top Lineage Fate-Activating &amp; Repressing Regulators</h2><p>Pearson alignment across 190 H1 CRISPRi perturbations × 30 human developmental lineages</p></div>
    <div class="s-body">
      <div class="card">
        <table>
          <thead><tr><th>Developmental Lineage</th><th>Top Activating Knockdowns (Pearson r)</th><th>Top Repressing / Anti-Diff KDs</th></tr></thead>
          <tbody>{driver_rows_html}</tbody>
        </table>
      </div>
    </div>
    <div class="s-ftr"><span>Project 1 · CellGemma Developmental Trajectory Study</span><span>Slide 9 / 11</span></div>
  </section>

  <!-- 10 -->
  <section class="slide">
    <div class="s-hdr"><h2>9. Result 5: Zero-Shot Non-Oracle &amp; Stage-2 Decoder Benchmarks</h2><p>Held-out evaluation across all 44 unseen perturbations in ARC_H1_VAL</p></div>
    <div class="s-body">
      <div class="card" style="padding:10px;"><img class="fig" style="max-height:310px;" src="data:image/png;base64,{b64['fig4']}" alt="Benchmarks" /></div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;">
        <div class="card b-teal"><h3>Non-Oracle STRING-KG</h3><p style="font-size:12.5px;margin:0;">48D STRING-KG Ridge beats Mean Shift (<b>0.1479</b> vs 0.1379 Pearson Δ; Overlap@50 <b>0.1041</b> vs 0.0764; DirAcc@100 <b>63.34%</b>) without oracle test labels.</p></div>
        <div class="card b-amber"><h3>Why α=50 Loss Matters</h3><p style="font-size:12.5px;margin:0;">With exact oracle ranks, calibrated MLP doubles fidelity (<b>0.5006</b> vs 0.2474). With noisy ranks, CellGemma’s conservative α=50 decoder (<b>0.1271</b>) prevents noise blow-up (0.0606).</p></div>
      </div>
    </div>
    <div class="s-ftr"><span>Project 1 · CellGemma Developmental Trajectory Study</span><span>Slide 10 / 11</span></div>
  </section>

  <!-- 11 -->
  <section class="slide">
    <div class="s-hdr"><h2>10. Conclusions, Reproducibility &amp; Next: Project 2</h2><p>Complete deliverables verified on disk &amp; published on GitHub</p></div>
    <div class="s-body two-col">
      <div class="card b-teal">
        <h3>Key Conclusions</h3>
        <ul>
          <li>Unified <b>1.28M</b> developmental cells across 8 atlases with <b>190</b> H1 CRISPRi perturbations over <b>10,956</b> shared HGNC genes.</li>
          <li>Proved protein-coding CP10k renorm improves cross-assay alignment between H1, 10x embryos, and sci-RNA-seq3 organs.</li>
          <li>Identified chromatin fate switches: <code>DOT1L</code>, <code>PRDM14</code>, <code>SOX2</code>, <code>KDM1A</code> vs. pluripotency-retaining <code>SMARCB1</code>.</li>
          <li>Quantified both halves of Stage-2 decoding: calibration doubles oracle ceiling (<code>0.5006</code>) while α=50 stabilizes noisy inference.</li>
        </ul>
      </div>
      <div class="card b-blue">
        <h3>Deliverables &amp; Next Step</h3>
        <ul>
          <li><b>GitHub:</b> <code>github.com/ashwini25177/cellgemma-embryo-dev</code></li>
          <li><b>Interactive Web Interface:</b> <code>project1_interactive_study.html</code> (5-tab explorer)</li>
          <li><b>Google Colab Ready:</b> <code>project1_cellgemma_colab_eval.ipynb</code> + 240 prompts</li>
          <li><b>Next — Project 2:</b> <i>Transferring Virtual Cell Perturbation Decoders from Immortalized Cancer Lines to Healthy Primary Human Tissues &amp; Organoids</i>.</li>
        </ul>
      </div>
    </div>
    <div class="s-ftr"><span>Project 1 · CellGemma Developmental Trajectory Study</span><span>Slide 11 / 11</span></div>
  </section>
</div>

<div class="dots" id="dots"></div>

<script>
const slides = [...document.querySelectorAll('.slide')];
const dotsWrap = document.getElementById('dots');
let cur = 0;
slides.forEach((_, i) => {{
  const d = document.createElement('button');
  d.className = 'dot' + (i === 0 ? ' active' : '');
  d.onclick = () => show(i);
  dotsWrap.appendChild(d);
}});
const dots = [...document.querySelectorAll('.dot')];
function show(idx) {{
  cur = (idx + slides.length) % slides.length;
  slides.forEach((s, i) => s.classList.toggle('active', i === cur));
  dots.forEach((d, i) => d.classList.toggle('active', i === cur));
  document.getElementById('counter').textContent = `${{cur + 1}} / ${{slides.length}}`;
}}
document.getElementById('prevBtn').onclick = () => show(cur - 1);
document.getElementById('nextBtn').onclick = () => show(cur + 1);
document.getElementById('fsBtn').onclick = () => {{
  if (!document.fullscreenElement) document.documentElement.requestFullscreen();
  else document.exitFullscreen();
}};
document.addEventListener('keydown', e => {{
  if (e.key === 'ArrowRight' || e.key === ' ') show(cur + 1);
  if (e.key === 'ArrowLeft') show(cur - 1);
}});
</script>
</body>
</html>
"""
    out_html = OUTPUT_DIR / "Project1_CellGemma_Interactive_Slides.html"
    out_html.write_text(html, encoding="utf-8")
    return out_html


def main() -> None:
    audit = json.loads((OUTPUT_DIR / "project1_data_audit.json").read_text(encoding="utf-8"))
    renorm_df = pd.read_csv(OUTPUT_DIR / "cross_assay_renorm_comparison.csv")
    pca_df = pd.read_csv(OUTPUT_DIR / "developmental_manifold_pca2d.csv")
    prog_df = pd.read_csv(OUTPUT_DIR / "developmental_program_shifts.csv")
    e2e_df = pd.read_csv(OUTPUT_DIR / "non_oracle_e2e_benchmark_val44.csv")
    oracle_df = pd.read_csv(OUTPUT_DIR / "vcc_decoder_benchmark_val44.csv")
    drivers_df = pd.read_csv(OUTPUT_DIR / "top_fate_driving_perturbations.csv")

    figs = make_figures(renorm_df, pca_df, prog_df, e2e_df, oracle_df)
    out_pptx = build_pptx(figs, audit, drivers_df)
    out_html = build_interactive_html_slides(figs, audit, drivers_df)

    DESKTOP_DIR.mkdir(parents=True, exist_ok=True)
    desk_pptx = DESKTOP_DIR / out_pptx.name
    desk_html = DESKTOP_DIR / out_html.name
    shutil.copy2(out_pptx, desk_pptx)
    shutil.copy2(out_html, desk_html)

    print(f"PPTX saved -> {out_pptx} ({out_pptx.stat().st_size:,} bytes)")
    print(f"PPTX copied to Desktop -> {desk_pptx} ({desk_pptx.stat().st_size:,} bytes)")
    print(f"Interactive Slides HTML -> {out_html} ({out_html.stat().st_size:,} bytes)")
    print(f"Interactive Slides copied to Desktop -> {desk_html} ({desk_html.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
