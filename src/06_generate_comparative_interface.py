"""Step 6: Generate a rich, multi-tab interactive web interface comparing the Previous Study
(Google DeepMind CellGemma + Arc Institute VCC 2025), What We Did (5-step pipeline),
and Our Study Results across developmental lineages, perturbations, and Stage-2 decoders.
"""

from __future__ import annotations

import json
import pandas as pd

from cellgemma_utils import OUTPUT_DIR


def load_sample_prompts(jsonl_path, max_per_combo: int = 1) -> list[dict]:
    wanted_lineages = {
        "Embryo_NeuralCrest",
        "Embryo_NeuralProgenitor",
        "Embryo_Forelimb_Mesenchyme",
        "Embryo_Female_GermCell",
        "Fetal_Kidney_Podocyte",
        "Fetal_Lung_Epithelium",
        "Cao_Fetal_Telencephalon_GlutNeuron",
        "Cao_Fetal_Heart_All",
    }
    wanted_perts = {"DOT1L", "PRDM14", "SOX2", "SMARCB1", "PAXIP1"}
    samples = []
    if not jsonl_path.exists():
        return samples
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["lineage_id"] in wanted_lineages and rec["perturbation"] in wanted_perts:
                p = rec["prompt"]
                # Keep full structure readable without bloating HTML beyond ~200 KB
                samples.append(
                    {
                        "lineage_id": rec["lineage_id"],
                        "perturbation": rec["perturbation"],
                        "vcc_split": rec["vcc_split"],
                        "top_stage": rec["top_stage"],
                        "prompt_chars": len(p),
                        "prompt_preview": p[:2600] + ("\n... [truncated for browser preview]" if len(p) > 2600 else ""),
                    }
                )
    return samples


def main() -> None:
    audit = json.loads((OUTPUT_DIR / "project1_data_audit.json").read_text(encoding="utf-8"))
    pca_df = pd.read_csv(OUTPUT_DIR / "developmental_manifold_pca2d.csv")
    div_df = pd.read_csv(OUTPUT_DIR / "lineage_vs_h1_divergence.csv")
    renorm_df = pd.read_csv(OUTPUT_DIR / "cross_assay_renorm_comparison.csv")
    prog_df = pd.read_csv(OUTPUT_DIR / "developmental_program_shifts.csv")
    e2e_df = pd.read_csv(OUTPUT_DIR / "non_oracle_e2e_benchmark_val44.csv")
    oracle_df = pd.read_csv(OUTPUT_DIR / "vcc_decoder_benchmark_val44.csv")
    drivers_df = pd.read_csv(OUTPUT_DIR / "top_fate_driving_perturbations.csv")
    reg_df = pd.read_csv(OUTPUT_DIR / "vcc_developmental_regulators.csv")

    merged_val = pd.merge(
        e2e_df,
        oracle_df[
            [
                "perturbation",
                "cellgemma_dec_oracle_pearson",
                "custom_mlp_oracle_pearson",
                "cellgemma_dec_overlap50",
                "custom_mlp_overlap50",
                "cellgemma_dec_dir100",
                "custom_mlp_dir100",
            ]
        ],
        on="perturbation",
        how="left",
    )

    sample_prompts = load_sample_prompts(OUTPUT_DIR / "developmental_perturbation_prompts.jsonl")

    payload = {
        "vcc_summary": audit["vcc_summary"],
        "common_genes": audit["common_hgnc_genes_across_all_datasets"],
        "atlases": [
            {
                "file": a["file"],
                "size_mb": a["size_mb"],
                "n_cells": a["n_cells"],
                "n_vars": a["n_vars"],
                "overlap_cg": a["overlap_cellgemma_vcc_genes"],
                "overlap_cg_pct": a["overlap_cellgemma_pct"],
                "overlap_pie": a["overlap_pie_vcc_genes"],
                "overlap_pie_pct": a["overlap_pie_vcc_pct"],
                "stages": a["top_development_stages"],
                "tissues": a["top_tissues"],
                "cell_types": a["top_cell_types"],
            }
            for a in audit["developmental_atlases"]
        ],
        "pca": pca_df.to_dict(orient="records"),
        "divergence": div_df.to_dict(orient="records"),
        "renorm": renorm_df.to_dict(orient="records"),
        "programs": prog_df.to_dict(orient="records"),
        "drivers": drivers_df.to_dict(orient="records"),
        "val_perts": merged_val.to_dict(orient="records"),
        "dev_regulators": reg_df.to_dict(orient="records"),
        "sample_prompts": sample_prompts,
        "summary_metrics": {
            "pearson": {
                "mean_shift": round(float(merged_val["mean_shift_pearson"].mean()), 4),
                "string_ridge": round(float(merged_val["string_ridge_pearson"].mean()), 4),
                "string_cg_dec": round(float(merged_val["string_plus_cg_vcc_dec_pearson"].mean()), 4),
                "string_cal_mlp": round(float(merged_val["string_plus_cal_mlp_pearson"].mean()), 4),
                "oracle_cg_dec": round(float(merged_val["cellgemma_dec_oracle_pearson"].mean()), 4),
                "oracle_cal_mlp": round(float(merged_val["custom_mlp_oracle_pearson"].mean()), 4),
            },
            "overlap50": {
                "mean_shift": round(float(merged_val["mean_shift_overlap50"].mean()), 4),
                "string_ridge": round(float(merged_val["string_ridge_overlap50"].mean()), 4),
                "string_cal_mlp": round(float(merged_val["string_plus_cal_mlp_overlap50"].mean()), 4),
                "oracle_cg_dec": round(float(merged_val["cellgemma_dec_overlap50"].mean()), 4),
                "oracle_cal_mlp": round(float(merged_val["custom_mlp_overlap50"].mean()), 4),
            },
            "dir100": {
                "string_ridge": round(float(merged_val["string_ridge_dir100"].mean()), 4),
                "string_cal_mlp": round(float(merged_val["string_plus_cal_mlp_dir100"].mean()), 4),
                "oracle_cg_dec": round(float(merged_val["cellgemma_dec_dir100"].mean()), 4),
                "oracle_cal_mlp": round(float(merged_val["custom_mlp_dir100"].mean()), 4),
            },
        },
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Project 1 Interactive Study — CellGemma Developmental Perturbation Modeling</title>
<style>
  :root {{
    --bg: #080d1a; --surface: #10172b; --surface2: #16203d; --border: #273561;
    --text: #eef2ff; --muted: #98a6cc; --teal: #2dd4bf; --blue: #60a5fa;
    --amber: #fbbf24; --rose: #fb7185; --violet: #a78bfa;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: Inter, "Segoe UI", system-ui, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  .wrap {{ max-width: 1380px; margin: 0 auto; padding: 24px 20px 60px; }}
  header {{ background: linear-gradient(135deg, #101a38 0%, #0d1428 100%); border: 1px solid var(--border); border-radius: 16px; padding: 22px 24px; margin-bottom: 18px; }}
  .eyebrow {{ font-size: 11px; text-transform: uppercase; letter-spacing: .1em; color: var(--teal); font-weight: 700; margin-bottom: 6px; }}
  h1 {{ margin: 0 0 8px; font-size: 25px; font-weight: 750; }}
  .lead {{ margin: 0; color: var(--muted); font-size: 14px; max-width: 980px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-top: 18px; }}
  .kpi {{ background: rgba(22, 32, 61, 0.85); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; }}
  .kpi .k {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .05em; }}
  .kpi .v {{ font-size: 22px; font-weight: 800; margin: 3px 0; color: var(--teal); }}
  .kpi .s {{ font-size: 11px; color: var(--muted); }}

  nav.tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 18px; position: sticky; top: 8px; z-index: 20; background: rgba(8,13,26,0.92); backdrop-filter: blur(8px); padding: 8px 0; }}
  .tab-btn {{ background: var(--surface); color: var(--muted); border: 1px solid var(--border); border-radius: 10px; padding: 10px 15px; font-size: 13px; font-weight: 600; cursor: pointer; transition: all .15s; }}
  .tab-btn:hover {{ color: var(--text); border-color: var(--blue); }}
  .tab-btn.active {{ background: linear-gradient(135deg, rgba(45,212,191,.18), rgba(96,165,250,.18)); color: #fff; border-color: var(--teal); }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}

  .grid {{ display: grid; grid-template-columns: repeat(12, 1fr); gap: 16px; }}
  .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 18px; }}
  .span-12 {{ grid-column: span 12; }} .span-7 {{ grid-column: span 7; }} .span-6 {{ grid-column: span 6; }} .span-5 {{ grid-column: span 5; }} .span-4 {{ grid-column: span 4; }} .span-8 {{ grid-column: span 8; }}
  h2 {{ margin: 0 0 10px; font-size: 17px; color: #f8fafc; }}
  h3 {{ margin: 0 0 8px; font-size: 14px; color: var(--teal); }}
  p.desc {{ margin: 0 0 12px; font-size: 13px; color: var(--muted); }}

  .study-box {{ border-left: 4px solid var(--blue); background: var(--surface2); border-radius: 10px; padding: 16px; height: 100%; }}
  .study-box.ours {{ border-left-color: var(--teal); }}
  ul.clean {{ margin: 8px 0 0; padding-left: 18px; font-size: 13px; color: #dbeafe; }}
  ul.clean li {{ margin-bottom: 7px; }}
  .tag {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; background: rgba(96,165,250,.15); color: var(--blue); }}
  .tag.teal {{ background: rgba(45,212,191,.16); color: var(--teal); }}
  .tag.amber {{ background: rgba(251,191,36,.16); color: var(--amber); }}
  .tag.rose {{ background: rgba(251,113,133,.16); color: var(--rose); }}

  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #1d284b; text-align: left; vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 600; position: sticky; top: 0; background: var(--surface); }}
  .scroll {{ max-height: 410px; overflow: auto; border: 1px solid #1d284b; border-radius: 10px; }}

  /* Stepper */
  .stepper {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin-bottom: 16px; }}
  .step-card {{ background: var(--surface2); border: 1px solid var(--border); border-radius: 10px; padding: 12px; cursor: pointer; text-align: left; color: var(--text); }}
  .step-card.active {{ border-color: var(--teal); box-shadow: 0 0 0 1px var(--teal) inset; background: #18274d; }}
  .step-num {{ font-size: 11px; font-weight: 700; color: var(--teal); text-transform: uppercase; }}
  .step-title {{ font-size: 13px; font-weight: 700; margin-top: 4px; }}
  .step-detail {{ background: var(--surface2); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }}

  /* Controls & Charts */
  .controls {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 12px; }}
  .pill-btn {{ background: var(--surface2); color: var(--muted); border: 1px solid var(--border); border-radius: 999px; padding: 6px 12px; font-size: 12px; cursor: pointer; }}
  .pill-btn.active {{ background: rgba(45,212,191,.18); color: #fff; border-color: var(--teal); }}
  input[type="text"], select {{ background: var(--surface2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 11px; font-size: 13px; }}
  svg {{ width: 100%; height: auto; background: #0a1022; border-radius: 10px; border: 1px solid #1d284b; }}
  pre.prompt-box {{ background: #070b16; border: 1px solid var(--border); border-radius: 10px; padding: 14px; font-size: 12px; color: #cbd5e1; white-space: pre-wrap; max-height: 430px; overflow: auto; }}

  .callout {{ background: rgba(251,191,36,.08); border: 1px solid rgba(251,191,36,.35); border-radius: 10px; padding: 12px 14px; font-size: 13px; color: #fef3c7; margin-top: 12px; }}
  #tip {{ position: fixed; pointer-events: none; background: #070b16; border: 1px solid var(--teal); padding: 9px 11px; border-radius: 8px; font-size: 12px; display: none; z-index: 99; max-width: 300px; box-shadow: 0 10px 30px rgba(0,0,0,.5); }}

  @media (max-width: 1024px) {{
    .kpis, .stepper {{ grid-template-columns: repeat(2, 1fr); }}
    .span-7, .span-6, .span-5, .span-4, .span-8 {{ grid-column: span 12; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="eyebrow">Project 1 · Comparative Research Interface · CellGemma × Human Developmental Atlases</div>
    <h1>In Silico Perturbation Modeling of Human Embryonic &amp; Organ Developmental Trajectories Beyond H1 hESCs</h1>
    <p class="lead">
      Interactive comparison between the <strong>Previous Study (Google DeepMind CellGemma &amp; Arc Institute Virtual Cell Challenge 2025)</strong> and <strong>Our Study</strong>—explaining the exact gap, what we built step by step, and how H1 hESC CRISPRi knockdowns align with <code>1.28 million</code> primary human embryonic and fetal organ cells.
    </p>
    <div class="kpis">
      <div class="kpi"><div class="k">Developmental Single Cells</div><div class="v">1,279,819</div><div class="s">8 CZ CELLxGENE atlases (CS15 → 22 wpf)</div></div>
      <div class="kpi"><div class="k">Universal HGNC Genes</div><div class="v">10,956</div><div class="s">Shared across all 8 atlases + VCC + CellGemma</div></div>
      <div class="kpi"><div class="k">Non-Oracle STRING-KG</div><div class="v">0.1479</div><div class="s">Pearson Δ on 44 unseen vs 0.1379 Mean Shift</div></div>
      <div class="kpi"><div class="k">Decoder Calibration Ceiling</div><div class="v">0.5006</div><div class="s">Calibrated MLP vs 0.2474 shipped VCC decoder</div></div>
      <div class="kpi"><div class="k">Stage-1 GPU Prompts Built</div><div class="v">240</div><div class="s">30 embryonic/fetal lineages × 8 regulators</div></div>
    </div>
  </header>

  <nav class="tabs">
    <button class="tab-btn active" data-tab="compare">1. Previous Study vs. Our Study</button>
    <button class="tab-btn" data-tab="pipeline">2. What We Did (5-Step Pipeline)</button>
    <button class="tab-btn" data-tab="manifold">3. Developmental Manifold &amp; Fate Shifts</button>
    <button class="tab-btn" data-tab="benchmarks">4. Model &amp; Decoder Benchmarks</button>
    <button class="tab-btn" data-tab="explorer">5. Atlases &amp; Prompt Explorer</button>
  </nav>

  <!-- TAB 1: PREVIOUS STUDY VS OUR STUDY -->
  <section id="tab-compare" class="panel active">
    <div class="grid">
      <div class="card span-6">
        <div class="study-box">
          <span class="tag">Previous Study Baseline (Dec 2026)</span>
          <h2 style="margin-top:8px;">Google DeepMind CellGemma + Arc Institute VCC 2025</h2>
          <p class="desc">What the original study built and where its developmental generalization stops.</p>
          <ul class="clean">
            <li><strong>Architecture:</strong> Two-stage system built on <code>Gemma 4 E4B</code> (<code>4.5B</code> effective / <code>8B</code> total params) with a <code>282K</code> gene-native tokenizer (<code>19,881</code> coding gene tokens) + dataset-specific Stage-2 <code>ExpressionDecoder</code> MLPs.</li>
            <li><strong>Stage 1 Pre-training:</strong> Continually pre-trained on <code>445.7M</code> unperturbed single cells (<code>45%</code> CZ CELLxGENE/HCA, <code>45%</code> scBaseCount, <code>10%</code> WikiCrow) spanning human organs and developmental stages.</li>
            <li><strong>Stage 2 Perturbations:</strong> Fine-tuned on <code>10</code> perturbation datasets (<code>119.4M</code> raw profiles), heavily dominated by <strong>cancer cell lines</strong> (Tahoe-100M, SciPlex, L1000, Replogle) and <strong>adult PBMCs</strong> (Parse 10M, Dong).</li>
            <li><strong>Developmental Gap:</strong> The <em>only</em> developmental perturbation dataset is <strong>VCC 2025 in pluripotent H1 hESCs</strong> (<code>0.16 ± 0.02</code> Pearson Δ vs. <code>0.11 ± 0.01</code> Mean Shift). No post-implantation embryonic or fetal organ perturbation benchmark or decoder calibration exists.</li>
            <li><strong>Sample Control Gap:</strong> Shipped <code>controls_sample.json</code> only includes <code>tahoe</code> (A549) and <code>k562</code>—no H1 hESC (<code>vcc</code>) control cells.</li>
          </ul>
        </div>
      </div>

      <div class="card span-6">
        <div class="study-box ours">
          <span class="tag teal">Our Project 1 Study</span>
          <h2 style="margin-top:8px;">Bridging H1 hESCs to Post-Implantation Embryonic &amp; Fetal Organs</h2>
          <p class="desc">How we extended CellGemma’s developmental data, fixed assay alignment, and benchmarked transfer.</p>
          <ul class="clean">
            <li><strong>Multi-Organ Developmental Corpus:</strong> Curated and verified <strong>8 CZ CELLxGENE human developmental atlases</strong> (<code>1,279,819</code> single cells from <code>Carnegie stage 15</code> to <code>22 weeks post-fertilization</code> across neural crest, meninges, limb, kidney, lung, male/female gonads, and 15 fetal organs).</li>
            <li><strong>Solved Missing Control Baseline:</strong> Reconstructed the exact H1 hESC (<code>CVCL_9771</code>) control vector from Arc Institute’s <code>PIE_arc_vcc_25</code> (<code>38,176</code> controls; <code>190</code> CRISPRi perturbations over <code>12,286</code> genes).</li>
            <li><strong>Fixed Cross-Assay Normalization:</strong> Proved that normalizing strictly within the <code>10,956</code> shared protein-coding genes boosts top-1,000 <code>Source:</code> gene-sentence Jaccard similarity vs. H1 hESCs across every lineage (e.g., Female Germ Cell <code>0.2315 → 0.2587</code>).</li>
            <li><strong>Discovered Developmental Fate Drivers:</strong> Scored all <code>190</code> H1 CRISPRi knockdowns against <code>30</code> embryonic/fetal organ lineages—pinpointing <code>DOT1L</code>, <code>PRDM14</code>, and <code>KDM1A</code> as somatic differentiation drivers vs. <code>SMARCB1</code> as pluripotency-retaining.</li>
            <li><strong>Evaluated Non-Oracle &amp; Decoder Transfer:</strong> Demonstrated that a pure STRING-v2023 KG Ridge surrogate beats Mean Shift on <code>44</code> unseen knockdowns (<code>0.1479</code> vs <code>0.1379</code>; Overlap@50 <code>0.1041</code> vs <code>0.0764</code>), and explained why CellGemma’s $\alpha=50$ decoder prevents noise blow-up while recalibration doubles the oracle ceiling (<code>0.2474 → 0.5006</code>).</li>
          </ul>
        </div>
      </div>

      <div class="card span-12">
        <h2>Side-by-Side Comparison Matrix: Previous Study vs. Our Study</h2>
        <table>
          <thead>
            <tr>
              <th>Dimension</th>
              <th>Previous Study (CellGemma + VCC 2025)</th>
              <th>Our Study (Project 1)</th>
              <th>Impact / Takeaway</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Embryonic / Fetal Scope</strong></td>
              <td>Pre-training sees unlabeled HCA/CELLxGENE atlases; perturbation data stops at pluripotent <strong>H1 hESCs</strong>.</td>
              <td><strong>30</strong> post-implantation lineages across <strong>8 human atlases</strong> (<code>1.28M</code> cells, CS15–22 wpf).</td>
              <td>Connects pluripotent perturbations directly to organogenesis trajectories.</td>
            </tr>
            <tr>
              <td><strong>Gene Harmonization</strong></td>
              <td><code>18,080</code> VCC genes; <code>19,881</code> STRING KG genes; raw atlas counts vary (<code>22.8k–45.7k</code> vars).</td>
              <td>Aligned <strong><code>10,956</code> universal HGNC genes</strong> across all 10 datasets with coding-only CP10k renorm.</td>
              <td>Increases top-1k <code>Source:</code> gene overlap across 10x &amp; sci-RNA-seq3.</td>
            </tr>
            <tr>
              <td><strong>Stage-1 Inference Ready</strong></td>
              <td>Generic <code>controls_sample.json</code> lacks <code>vcc</code> control cells.</td>
              <td>Built <strong><code>240</code> developmental Stage-1 prompts</strong> + Google Colab GPU notebook.</td>
              <td>Enables immediate zero-shot <code>google/cellgemma-e4b</code> testing on organs.</td>
            </tr>
            <tr>
              <td><strong>Non-Oracle Unseen KD (`44` VAL)</strong></td>
              <td>CellGemma full LLM reported <code>0.16 ± 0.02</code> Pearson Δ vs. <code>0.11 ± 0.01</code> Mean Shift on VCC.</td>
              <td>CPU-runnable <strong>STRING-KG Ridge</strong> achieves <code>0.1479</code> Pearson Δ (vs <code>0.1379</code> Mean Shift) &amp; <code>0.1041</code> Overlap@50.</td>
              <td>Demonstrates strong biological signal from STRING PPI topology alone.</td>
            </tr>
            <tr>
              <td><strong>Stage-2 Decoder Calibration</strong></td>
              <td>Pretrained <code>decoders/vcc/</code> reaches <code>0.2474</code> oracle Pearson Δ on <code>PIE_arc_vcc_25</code> CP10k.</td>
              <td>Calibrated <code>ARC_H1</code> MLP doubles oracle ceiling to <strong><code>0.5006</code></strong> (Overlap@50 <code>0.5327</code>), while showing why $\alpha=50$ guards against noisy ranks.</td>
              <td>Quantifies exact assay mismatch + noise-resistance tradeoff.</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 2: WHAT WE DID (5-STEP PIPELINE) -->
  <section id="tab-pipeline" class="panel">
    <div class="card">
      <h2>What We Did: Click Any Pipeline Step to Inspect Exact Implementation &amp; Findings</h2>
      <p class="desc">All code runs reproducibly in Python 3.11 (<code>uv</code> + pure-NumPy <code>safetensors</code> decoder + memory-safe HDF5 CSR slicing on 8 GB RAM).</p>
      <div class="stepper" id="stepperBtns"></div>
      <div class="step-detail" id="stepDetail"></div>
    </div>
  </section>

  <!-- TAB 3: DEVELOPMENTAL MANIFOLD & FATE SHIFTS -->
  <section id="tab-manifold" class="panel">
    <div class="grid">
      <div class="card span-7">
        <h2>2D Developmental PCA Manifold (51.46% Variance Explained)</h2>
        <div class="controls">
          <span style="font-size:12px;color:var(--muted);">Filter group:</span>
          <button class="pill-btn active" data-pca="all">All Nodes (42)</button>
          <button class="pill-btn" data-pca="early">Early Embryo (Neural / Limb / Kidney / Lung)</button>
          <button class="pill-btn" data-pca="gonad">Gonads (Male &amp; Female)</button>
          <button class="pill-btn" data-pca="cao">Cao Fetal Organs (10–18 wpf)</button>
          <button class="pill-btn" data-pca="pert">H1 + Perturbed Vectors</button>
        </div>
        <svg id="pcaSvg" viewBox="0 0 780 450"></svg>
        <p class="desc" style="margin-top:8px;">Hover any point for exact coordinates &amp; source atlas. Red lines trace differentiation shifts from <code>H1_hESC_Control</code> upon CRISPRi knockdown.</p>
      </div>

      <div class="card span-5">
        <h2>Lineage Marker Divergence vs. H1 hESCs</h2>
        <p class="desc">Tracking pluripotency exit (<code>POU5F1</code>), neuroectoderm (<code>SOX2</code>), and neural crest (<code>SOX10</code>) across 30 lineages.</p>
        <div class="scroll" id="divTableWrap"></div>
      </div>

      <div class="card span-12">
        <h2>Developmental Gene-Program Shifts Across Key H1 CRISPRi Knockdowns (Mean Δlog1p)</h2>
        <p class="desc">Click any perturbation row below to read the mechanistic interpretation of how that knockdown alters germ-layer and organ programs.</p>
        <div id="progHeatmapWrap" style="overflow-x:auto;"></div>
        <div class="callout" id="progNote">Click a perturbation row above (e.g., <strong>DOT1L</strong>, <strong>PRDM14</strong>, <strong>SMARCB1</strong>, <strong>KDM1A</strong>) to highlight its developmental trajectory.</div>
      </div>

      <div class="card span-12">
        <h2>All 30 Embryonic &amp; Fetal Organ Lineages — Top Activating vs. Repressing H1 Knockdowns</h2>
        <div class="controls">
          <input type="text" id="driverSearch" placeholder="Filter lineage or gene (e.g., Kidney, NeuralCrest, DOT1L)..." style="width:320px;" />
        </div>
        <div class="scroll" id="driverTableWrap"></div>
      </div>
    </div>
  </section>

  <!-- TAB 4: MODEL & DECODER BENCHMARKS -->
  <section id="tab-benchmarks" class="panel">
    <div class="grid">
      <div class="card span-6">
        <h2>Aggregate Benchmark on 44 Unseen <code>ARC_H1_VAL</code> Knockdowns</h2>
        <div class="controls">
          <span style="font-size:12px;color:var(--muted);">Metric:</span>
          <button class="pill-btn active" data-metric="pearson">Pearson Δ</button>
          <button class="pill-btn" data-metric="overlap50">Overlap@50</button>
          <button class="pill-btn" data-metric="dir100">Direction Acc@100</button>
        </div>
        <svg id="aggBenchSvg" viewBox="0 0 560 320"></svg>
        <div class="callout" id="benchInsight"></div>
      </div>

      <div class="card span-6">
        <h2>Cross-Assay Protein-Coding Re-Normalization Gain (Top-1,000 Jaccard)</h2>
        <p class="desc">Subsetting to the <code>10,956</code> shared HGNC genes prior to CP10k normalization improves <code>Source:</code> cell-sentence alignment vs. H1 hESCs across every lineage.</p>
        <svg id="renormSvg" viewBox="0 0 560 320"></svg>
      </div>

      <div class="card span-12">
        <h2>Per-Gene Held-Out Benchmark Explorer (<code>44</code> Unseen Perturbations in <code>ARC_H1_VAL</code>)</h2>
        <div class="controls">
          <label style="font-size:12px;color:var(--muted);">Inspect specific knockdown:</label>
          <select id="pertSelect"></select>
          <input type="text" id="valSearch" placeholder="Filter table by gene..." />
        </div>
        <div id="pertSpotlight" class="step-detail" style="margin-bottom:14px;"></div>
        <div class="scroll" id="valTableWrap"></div>
      </div>
    </div>
  </section>

  <!-- TAB 5: ATLASES & PROMPT EXPLORER -->
  <section id="tab-explorer" class="panel">
    <div class="grid">
      <div class="card span-12">
        <h2>Curated Developmental Atlases (`8` CZ CELLxGENE `.h5ad` Files — `1,279,819` Cells)</h2>
        <div class="grid" id="atlasCards"></div>
      </div>

      <div class="card span-12">
        <h2>Generated Stage-1 CellGemma Prompt Previewer (Ready for Google Colab GPU)</h2>
        <p class="desc">Inspect the exact prompts saved in <code>outputs/developmental_perturbation_prompts.jsonl</code> (<code>240</code> total) combining developmental <code>Source:</code> cell sentences with STRING v2023 PPI priors.</p>
        <div class="controls">
          <label style="font-size:12px;color:var(--muted);">Lineage:</label>
          <select id="promptLineage"></select>
          <label style="font-size:12px;color:var(--muted);">Perturbation:</label>
          <select id="promptPert"></select>
        </div>
        <div id="promptMeta" style="font-size:12px;color:var(--teal);margin-bottom:8px;"></div>
        <pre class="prompt-box" id="promptPreview"></pre>
      </div>
    </div>
  </section>
</div>

<div id="tip"></div>

<script>
const DATA = {json.dumps(payload)};
const tip = document.getElementById('tip');
function showTip(e, html) {{
  tip.innerHTML = html; tip.style.display = 'block';
  tip.style.left = Math.min(window.innerWidth - 310, e.clientX + 12) + 'px';
  tip.style.top = (e.clientY + 12) + 'px';
}}
function hideTip() {{ tip.style.display = 'none'; }}

// Tab switching
document.querySelectorAll('.tab-btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
  }});
}});

// TAB 2: 5-Step Pipeline Stepper
const STEPS = [
  {{
    num: 'Step 1', title: 'Multi-Atlas Acquisition & QC', script: 'scripts/download_project1_core_data.ps1 & download_optional_large_datasets.ps1',
    summary: 'Acquired 33 verified files (8.05 GB total) spanning CellGemma VCC assets, Arc Institute PIE_arc_vcc_25 (297k H1 hESCs), and 8 CZ CELLxGENE human developmental atlases (1,279,819 cells).',
    details: [
      'Checked HDF5 magic headers (89 48 44 46 0D 0A 1A 0A), Parquet PAR1 footers, JSON closure, and SHA-256 checksums on all 8 NumPy arrays in PIE_arc_vcc_25.',
      'Detected raw vs normalized layers: the 2 embryonic meninges atlases store raw integer UMI counts directly in .X, while the other 6 store raw integer counts in .raw.X and normalized data in .X.'
    ],
    metrics: '8.047 GB verified | 100% SHA-256 match | 8 valid HDF5 atlases'
  }},
  {{
    num: 'Step 2', title: 'Gene & Normalization Harmonization', script: 'src/01_inspect_and_harmonize_data.py',
    summary: 'Unified gene vocabularies across CellGemma VCC (18,080 genes), PIE_arc_vcc_25 (12,286 genes), STRING KG (19,881 genes), and all 8 developmental atlases.',
    details: [
      'Identified 10,956 universal HGNC protein-coding genes present across every single dataset simultaneously (87.05%–97.52% CellGemma overlap per atlas).',
      'Fixed missing vcc control sample in controls_sample.json by aligning ARC_H1 non-targeting control mean expression (38,176 H1 cells) from ctrl_means.npy.',
      'Verified that re-normalizing CP10k + log1p strictly inside the 10,956 shared genes boosts top-1,000 Jaccard overlap across both 10x and sci-RNA-seq3 atlases.'
    ],
    metrics: '10,956 universal HGNC genes | 38,176 H1 hESC control cells aligned'
  }},
  {{
    num: 'Step 3', title: 'Cell Sentences & STRING KG Prompts', script: 'src/02_build_developmental_prompts.py',
    summary: 'Built 30 memory-safe raw-count developmental pseudobulks (up to 300 cells/lineage) and emitted 240 ready-to-run CellGemma Stage-1 prompts.',
    details: [
      'Summed sparse CSR rows directly from HDF5 without overflowing 7.83 GB system RAM, then applied CP10k + log1p normalization.',
      'Formatted top-1,000 expressed genes as CellGemma Source: sentences and paired them with Mean Global prediction: plus STRING v2023 PPI interaction triples from kg_sentences.json.'
    ],
    metrics: '30 developmental lineages | 240 prompts (developmental_perturbation_prompts.jsonl)'
  }},
  {{
    num: 'Step 4', title: 'Lineage Fate-Shift & PCA Modeling', script: 'src/03_analyze_vcc_vs_developmental_transfer.py & src/04_developmental_perturbation_model.py',
    summary: 'Computed the 190 × 30 CRISPRi-to-developmental-lineage fate shift matrix, 2D developmental PCA manifold, and 7 curated developmental gene-program scores.',
    details: [
      'Correlated all 190 H1 CRISPRi delta_p vectors against (Lineage_expr - H1_expr) across 12,286 genes.',
      'Identified DOT1L, PRDM14, KDM1A, SMARCA4, and RNF20 knockdowns as somatic lineage drivers that extinguish POU5F1 pluripotency, whereas SMARCB1 KD preserves pluripotency (+0.1635).'
    ],
    metrics: '190 × 30 fate matrix | 51.46% PCA variance in 2D | 7 developmental gene programs'
  }},
  {{
    num: 'Step 5', title: 'Non-Oracle & Stage-2 Decoder Eval', script: 'src/04_developmental_perturbation_model.py & notebooks/project1_cellgemma_colab_eval.ipynb',
    summary: 'Benchmarked end-to-end zero-shot prediction on 44 unseen ARC_H1_VAL perturbations using STRING-KG TF-IDF+SVD Ridge and pure-NumPy ExpressionDecoder MLPs.',
    details: [
      'Built 48-D STRING v2023 interaction embeddings + H1 baseline expression features for Ridge regression trained solely on ARC_H1 (146 perturbations).',
      'On 44 unseen perturbations, STRING-KG Ridge beats Mean Shift (0.1479 vs 0.1379 Pearson Δ; 0.1041 vs 0.0764 Overlap@50; 63.34% DirAcc@100).',
      'With oracle ranks, re-calibrating the MLP to ARC_H1 CP10k doubles Pearson Δ over CellGemma shipped VCC decoder (0.5006 vs 0.2474), while CellGemma asymmetric alpha=50 prevents noise amplification on imperfect ranks.'
    ],
    metrics: '0.1479 non-oracle Pearson Δ | 0.5006 calibrated oracle ceiling'
  }}
];
(function() {{
  const btns = document.getElementById('stepperBtns');
  const box = document.getElementById('stepDetail');
  function renderStep(i) {{
    const s = STEPS[i];
    btns.querySelectorAll('.step-card').forEach((c, idx) => c.classList.toggle('active', idx === i));
    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;align-items:center;">
        <div><span class="tag teal">${{s.num}}</span> <strong style="font-size:16px;margin-left:6px;">${{s.title}}</strong></div>
        <span class="tag amber">${{s.metrics}}</span>
      </div>
      <p style="margin:10px 0;font-size:13.5px;color:#e2e8f0;">${{s.summary}}</p>
      <div style="font-size:12px;color:var(--muted);margin-bottom:6px;">Script(s): <code>${{s.script}}</code></div>
      <ul class="clean">${{s.details.map(d => `<li>${{d}}</li>`).join('')}}</ul>
    `;
  }}
  btns.innerHTML = STEPS.map((s, i) => `
    <button class="step-card ${{i===0?'active':''}}" data-i="${{i}}">
      <div class="step-num">${{s.num}}</div>
      <div class="step-title">${{s.title}}</div>
    </button>`).join('');
  btns.querySelectorAll('.step-card').forEach(b => b.addEventListener('click', () => renderStep(+b.dataset.i)));
  renderStep(0);
}})();

// TAB 3: PCA Manifold with Interactive Filter
(function() {{
  const svg = document.getElementById('pcaSvg');
  const ptsAll = DATA.pca;
  const h1 = ptsAll.find(p => p.kind === 'hESC_Control');

  function matchFilter(p, mode) {{
    if (mode === 'all') return true;
    if (p.kind === 'hESC_Control') return true;
    if (mode === 'pert') return p.kind === 'Perturbed_H1_Endpoint';
    if (mode === 'gonad') return p.node.includes('Gonad') || p.node.includes('GermCell') || p.node.includes('Ovary') || p.node.includes('Testis') || p.node.includes('Epididymis') || p.node.includes('Mesonephros');
    if (mode === 'cao') return p.node.startsWith('Cao_Fetal');
    if (mode === 'early') return p.kind === 'Developmental_Lineage' && !p.node.startsWith('Cao_Fetal') && !p.node.includes('Male_') && !p.node.includes('Testis') && !p.node.includes('Epididymis');
    return true;
  }}

  function drawPCA(mode) {{
    const pts = ptsAll.filter(p => matchFilter(p, mode));
    const xs = pts.map(p => p.pc1), ys = pts.map(p => p.pc2);
    const minX = Math.min(...xs) - 4, maxX = Math.max(...xs) + 4;
    const minY = Math.min(...ys) - 4, maxY = Math.max(...ys) + 4;
    const W = 780, H = 450, P = 48;
    const sx = x => P + ((x - minX) / Math.max(1e-6, maxX - minX)) * (W - 2*P);
    const sy = y => H - P - ((y - minY) / Math.max(1e-6, maxY - minY)) * (H - 2*P);

    let out = `<line x1="${{P}}" y1="${{sy(0)}}" x2="${{W-P}}" y2="${{sy(0)}}" stroke="#1d284b" stroke-dasharray="4"/>`;
    out += `<line x1="${{sx(0)}}" y1="${{P}}" x2="${{sx(0)}}" y2="${{H-P}}" stroke="#1d284b" stroke-dasharray="4"/>`;
    out += `<text x="${{W/2}}" y="${{H-12}}" fill="#98a6cc" font-size="11.5" text-anchor="middle">PC1 (32.13% variance)</text>`;
    out += `<text x="16" y="${{H/2}}" fill="#98a6cc" font-size="11.5" text-anchor="middle" transform="rotate(-90 16 ${{H/2}})">PC2 (19.33% variance)</text>`;

    pts.filter(p => p.kind === 'Perturbed_H1_Endpoint').forEach(p => {{
      out += `<line x1="${{sx(h1.pc1)}}" y1="${{sy(h1.pc2)}}" x2="${{sx(p.pc1)}}" y2="${{sy(p.pc2)}}" stroke="rgba(251,113,133,0.55)" stroke-width="1.6"/>`;
    }});

    pts.forEach((p, idx) => {{
      const cx = sx(p.pc1), cy = sy(p.pc2);
      const col = p.kind === 'hESC_Control' ? '#fbbf24' : (p.kind === 'Perturbed_H1_Endpoint' ? '#fb7185' : (p.node.startsWith('Cao_') ? '#a78bfa' : '#60a5fa'));
      const r = p.kind === 'hESC_Control' ? 8.5 : (p.kind === 'Perturbed_H1_Endpoint' ? 6 : 5.5);
      out += `<circle cx="${{cx}}" cy="${{cy}}" r="${{r}}" fill="${{col}}" stroke="#080d1a" stroke-width="1.3" data-idx="${{idx}}" style="cursor:pointer"/>`;
      if (mode !== 'all' || p.kind === 'hESC_Control' || p.node.includes('NeuralCrest') || p.node.includes('Kidney_Podocyte') || p.node.includes('Limb_Mesenchyme') || p.node.includes('Female_GermCell') || p.node.includes('Male_GermCell') || p.node.includes('Cao_Fetal_Heart') || p.node.includes('Cao_Fetal_Telencephalon') || p.node === 'H1+DOT1L_KD' || p.node === 'H1+PRDM14_KD') {{
        out += `<text x="${{cx+8}}" y="${{cy+3}}" fill="#e2e8f0" font-size="10">${{p.node.replace('Cao_Fetal_','').replace('Embryo_','')}}</text>`;
      }}
    }});
    svg.innerHTML = out;
    svg.querySelectorAll('circle').forEach(c => {{
      c.addEventListener('mousemove', e => {{
        const p = pts[+c.dataset.idx];
        showTip(e, `<b>${{p.node}}</b><br/>Category: ${{p.kind}}<br/>PC1=${{p.pc1}}, PC2=${{p.pc2}}<br/>Source: ${{p.source_file}}`);
      }});
      c.addEventListener('mouseleave', hideTip);
    }});
  }}
  document.querySelectorAll('[data-pca]').forEach(btn => {{
    btn.addEventListener('click', () => {{
      document.querySelectorAll('[data-pca]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      drawPCA(btn.dataset.pca);
    }});
  }});
  drawPCA('all');
}})();

// Divergence table
(function() {{
  let h = '<table><thead><tr><th>Lineage</th><th>Pearson vs H1</th><th>Jaccard</th><th>POU5F1</th><th>SOX2</th><th>SOX10</th></tr></thead><tbody>';
  DATA.divergence.forEach(r => {{
    h += `<tr><td><b>${{r.lineage_id}}</b></td><td>${{r.pearson_vs_H1}}</td><td>${{r.top1k_jaccard_vs_H1}}</td><td>${{r.POU5F1_expr}}</td><td>${{r.SOX2_expr}}</td><td>${{r.SOX10_expr}}</td></tr>`;
  }});
  document.getElementById('divTableWrap').innerHTML = h + '</tbody></table>';
}})();

// Program Heatmap + Interactive Interpretation
const PROG_NOTES = {{
  DOT1L: '<strong>DOT1L KD (ARC_H1_VAL):</strong> Strongly represses Pluripotency (-0.2633) and Renal Nephrogenesis (-0.2467, e.g., PODXL), while activating Neuroectoderm CNS (+0.1012) and showing the highest positive fate shift across limb, kidney stroma, lung fibroblast, and radial glia.',
  PRDM14: '<strong>PRDM14 KD (ARC_H1):</strong> Largest collapse of Pluripotency_Epiblast (-0.3785) and Lung_Endoderm (-0.2707), paired with strong Limb_Mesoderm_Skeletal induction (+0.1949) and Neuroectoderm activation (+0.0605).',
  SMARCB1: '<strong>SMARCB1 KD (ARC_H1_VAL):</strong> Opposes differentiation—uniquely boosts Pluripotency_Epiblast (+0.1635) and Germ_Cell (+0.0338) while suppressing Neuroectoderm_CNS (-0.0798).',
  KDM1A: '<strong>KDM1A KD (ARC_H1):</strong> Elevates Neural_Crest_EMT (+0.0502) and Germ_Cell (+0.0553) while leading Cao fetal brain fate correlation (+0.286 Telencephalon).',
  SOX2: '<strong>SOX2 KD (ARC_H1):</strong> Collapses Pluripotency (-0.2772) and shifts toward Lung_Endoderm_Epithelium (+0.0822) and Limb_Mesoderm (+0.0278).',
  SALL4: '<strong>SALL4 KD (ARC_H1):</strong> Collapses Pluripotency (-0.2537) alongside broad somatic differentiation shifts.',
  PAXIP1: '<strong>PAXIP1 KD (ARC_H1_VAL):</strong> Moderately reduces Pluripotency (-0.1028), Renal (-0.1008), and Neuroectoderm (-0.0692).',
  SMARCA4: '<strong>SMARCA4 KD (ARC_H1):</strong> Shifts toward Limb_Mesoderm (+0.0227) and Renal (+0.0202) while suppressing Lung_Endoderm (-0.1735).',
  EHMT1: '<strong>EHMT1 KD (ARC_H1_VAL):</strong> Modest pluripotency loss (-0.0583) with broad 6,050 significant DEGs across chromatin targets.',
  CALM3: '<strong>CALM3 KD (ARC_H1):</strong> Anti-differentiation / baseline-retaining profile; slightly preserves Pluripotency (+0.0089) with negative shift correlations across somatic organs.',
  SH3BP4: '<strong>SH3BP4 KD (ARC_H1_VAL):</strong> Mild negative shift across embryonic somatic lineages despite high cell counts (2,925 validation cells).'
}};
(function() {{
  const progs = Object.keys(DATA.programs[0]).filter(k => k !== 'perturbation' && k !== 'context');
  let h = '<table><thead><tr><th>Perturbation</th><th>Split</th>' + progs.map(p => `<th>${{p.replace(/_/g,' ')}}</th>`).join('') + '</tr></thead><tbody>';
  DATA.programs.forEach(r => {{
    h += `<tr class="prog-row" data-p="${{r.perturbation}}" style="cursor:pointer"><td><b>${{r.perturbation}}</b></td><td><span class="tag">${{r.context}}</span></td>`;
    progs.forEach(p => {{
      const v = r[p];
      const alpha = Math.min(0.88, Math.abs(v) * 2.3);
      const bg = v >= 0 ? `rgba(45,212,191,${{alpha}})` : `rgba(251,113,133,${{alpha}})`;
      h += `<td style="background:${{bg}};color:${{alpha>0.48?'#05101f':'#eef2ff'}};font-weight:600">${{v>=0?'+':''}}${{v.toFixed(4)}}</td>`;
    }});
    h += '</tr>';
  }});
  document.getElementById('progHeatmapWrap').innerHTML = h + '</tbody></table>';
  document.querySelectorAll('.prog-row').forEach(tr => {{
    tr.addEventListener('click', () => {{
      const p = tr.dataset.p;
      document.getElementById('progNote').innerHTML = PROG_NOTES[p] || `Selected perturbation: <strong>${{p}}</strong>`;
    }});
  }});
}})();

// Drivers filterable table
(function() {{
  const wrap = document.getElementById('driverTableWrap');
  function renderDrivers(q) {{
    const ql = q.trim().toLowerCase();
    const rows = DATA.drivers.filter(r => !ql || r.lineage_id.toLowerCase().includes(ql) || r.top_activating_kds.toLowerCase().includes(ql) || r.top_repressing_kds.toLowerCase().includes(ql));
    let h = '<table><thead><tr><th>Developmental Lineage</th><th>Top Activating H1 Knockdowns</th><th>Top Repressing H1 Knockdowns</th></tr></thead><tbody>';
    rows.forEach(r => {{
      h += `<tr><td><b>${{r.lineage_id}}</b></td><td style="color:var(--teal)">${{r.top_activating_kds}}</td><td style="color:var(--rose)">${{r.top_repressing_kds}}</td></tr>`;
    }});
    wrap.innerHTML = h + '</tbody></table>';
  }}
  document.getElementById('driverSearch').addEventListener('input', e => renderDrivers(e.target.value));
  renderDrivers('');
}})();

// TAB 4: Benchmark Switcher + Cross-assay Renorm + Per-gene Inspector
(function() {{
  const svg = document.getElementById('aggBenchSvg');
  const note = document.getElementById('benchInsight');
  function drawMetric(m) {{
    const s = DATA.summary_metrics[m];
    let bars = [];
    if (m === 'pearson') {{
      bars = [
        ['Mean Shift Baseline (Non-Oracle)', s.mean_shift, '#98a6cc'],
        ['STRING-KG Ridge (Non-Oracle)', s.string_ridge, '#2dd4bf'],
        ['STRING + Pretrained CellGemma VCC Dec', s.string_cg_dec, '#60a5fa'],
        ['STRING + Unpenalized Calibrated MLP', s.string_cal_mlp, '#fb7185'],
        ['Oracle Ranks + Pretrained VCC Dec', s.oracle_cg_dec, '#60a5fa'],
        ['Oracle Ranks + Calibrated ARC_H1 MLP', s.oracle_cal_mlp, '#fbbf24']
      ];
      note.innerHTML = '<strong>Key Finding:</strong> Without oracle test labels, <b>STRING-KG Ridge (0.1479)</b> beats Mean Shift (0.1379). Under noisy predicted ranks, CellGemma’s conservative α=50 VCC decoder (<b>0.1271</b>) outperforms an unpenalized MLP (0.0606), whereas with exact oracle ranks, re-calibrating the MLP doubles accuracy (<b>0.5006</b> vs 0.2474).';
    }} else if (m === 'overlap50') {{
      bars = [
        ['Mean Shift Baseline', s.mean_shift, '#98a6cc'],
        ['STRING-KG Ridge (Non-Oracle)', s.string_ridge, '#2dd4bf'],
        ['STRING + Unpenalized MLP (Non-Oracle)', s.string_cal_mlp, '#fb7185'],
        ['Oracle Ranks + Pretrained VCC Dec', s.oracle_cg_dec, '#60a5fa'],
        ['Oracle Ranks + Calibrated ARC_H1 MLP', s.oracle_cal_mlp, '#fbbf24']
      ];
      note.innerHTML = '<strong>Top-50 DEG Recovery:</strong> Non-oracle STRING-KG Ridge improves Overlap@50 by <b>+36% relative</b> over Mean Shift (<code>0.1041</code> vs <code>0.0764</code>).';
    }} else {{
      bars = [
        ['STRING-KG Ridge (Non-Oracle)', s.string_ridge, '#2dd4bf'],
        ['STRING + Unpenalized MLP (Non-Oracle)', s.string_cal_mlp, '#fb7185'],
        ['Oracle Ranks + Pretrained VCC Dec', s.oracle_cg_dec, '#60a5fa'],
        ['Oracle Ranks + Calibrated ARC_H1 MLP', s.oracle_cal_mlp, '#fbbf24']
      ];
      note.innerHTML = '<strong>Top-100 Direction Accuracy:</strong> STRING-KG Ridge predicts the correct up/down regulation sign on <b>63.34%</b> of top-100 DEGs across completely unseen perturbations.';
    }}
    let html = '';
    const maxW = m === 'dir100' ? 280 : 420;
    bars.forEach((b, i) => {{
      const y = 24 + i * 48;
      const w = Math.max(4, b[1] * maxW);
      html += `<text x="14" y="${{y}}" fill="#eef2ff" font-size="11.5">${{b[0]}}</text>`;
      html += `<rect x="14" y="${{y+7}}" width="${{w}}" height="19" rx="5" fill="${{b[2]}}"/>`;
      html += `<text x="${{22+w}}" y="${{y+21}}" fill="#eef2ff" font-size="11.5" font-weight="700">${{b[1].toFixed(4)}}</text>`;
    }});
    svg.innerHTML = html;
  }}
  document.querySelectorAll('[data-metric]').forEach(btn => {{
    btn.addEventListener('click', () => {{
      document.querySelectorAll('[data-metric]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      drawMetric(btn.dataset.metric);
    }});
  }});
  drawMetric('pearson');

  // Cross-assay renorm SVG (selected representative rows)
  const renormRows = DATA.renorm.filter(r =>
    ['Embryo_Female_GermCell','Embryo_NeuralCrest','Fetal_Kidney_Podocyte','Fetal_Lung_Epithelium','Embryo_Male_GermCell','Cao_Fetal_Heart_All','Cao_Fetal_Telencephalon_GlutNeuron'].includes(r.lineage_id)
  );
  const rSvg = document.getElementById('renormSvg');
  let rHtml = `<text x="14" y="18" fill="#98a6cc" font-size="11">Raw Atlas CP10k (Blue) vs Common-10,956 Coding Renorm (Teal) — Top-1k Jaccard vs H1</text>`;
  renormRows.forEach((r, i) => {{
    const y = 42 + i * 39;
    const w1 = r.raw_top1k_jaccard * 720, w2 = r.common10k_top1k_jaccard * 720;
    rHtml += `<text x="14" y="${{y}}" fill="#e2e8f0" font-size="10.5">${{r.lineage_id.replace('Cao_Fetal_','Cao_').replace('Embryo_','')}}</text>`;
    rHtml += `<rect x="210" y="${{y-11}}" width="${{w1}}" height="9" rx="3" fill="#60a5fa"/><text x="${{216+w1}}" y="${{y-3}}" fill="#93c5fd" font-size="9.5">${{r.raw_top1k_jaccard.toFixed(4)}}</text>`;
    rHtml += `<rect x="210" y="${{y+1}}" width="${{w2}}" height="9" rx="3" fill="#2dd4bf"/><text x="${{216+w2}}" y="${{y+9}}" fill="#5eead4" font-size="9.5" font-weight="700">${{r.common10k_top1k_jaccard.toFixed(4)}}</text>`;
  }});
  rSvg.innerHTML = rHtml;

  // Per-gene Val44 Inspector
  const sel = document.getElementById('pertSelect');
  const spot = document.getElementById('pertSpotlight');
  const wrap = document.getElementById('valTableWrap');
  sel.innerHTML = DATA.val_perts.map(r => `<option value="${{r.perturbation}}">${{r.perturbation}} (${{r.n_fdr05_degs}} FDR<0.05 DEGs)</option>`).join('');
  function showSpotlight(pert) {{
    const r = DATA.val_perts.find(x => x.perturbation === pert);
    if (!r) return;
    spot.innerHTML = `
      <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;">
        <div><strong style="font-size:16px;color:var(--teal);">${{r.perturbation}}</strong> <span class="tag">${{r.n_fdr05_degs}} significant DEGs</span></div>
        <div style="font-size:12px;color:var(--muted);">Held-out unseen gene knockdown in <code>ARC_H1_VAL</code></div>
      </div>
      <div class="grid" style="margin-top:10px;">
        <div class="span-4"><b>Mean Shift r:</b> <code>${{r.mean_shift_pearson}}</code></div>
        <div class="span-4"><b>Non-Oracle STRING-KG Ridge r:</b> <code style="color:var(--teal)">${{r.string_ridge_pearson}}</code> (Dir@100: <code>${{r.string_ridge_dir100}}</code>)</div>
        <div class="span-4"><b>Non-Oracle STRING + CellGemma VCC Dec r:</b> <code style="color:var(--blue)">${{r.string_plus_cg_vcc_dec_pearson}}</code></div>
        <div class="span-4"><b>Oracle Pretrained CellGemma VCC Dec r:</b> <code>${{r.cellgemma_dec_oracle_pearson}}</code> (Overlap@50: <code>${{r.cellgemma_dec_overlap50}}</code>)</div>
        <div class="span-4"><b>Oracle Calibrated ARC_H1 MLP r:</b> <code style="color:var(--amber)">${{r.custom_mlp_oracle_pearson}}</code> (Overlap@50: <code>${{r.custom_mlp_overlap50}}</code>)</div>
      </div>
    `;
  }}
  sel.addEventListener('change', e => showSpotlight(e.target.value));
  showSpotlight(DATA.val_perts[0].perturbation);

  function renderValTable(q) {{
    const ql = q.trim().toLowerCase();
    const rows = DATA.val_perts.filter(r => !ql || r.perturbation.toLowerCase().includes(ql));
    let h = '<table><thead><tr><th>Perturbation</th><th>FDR&lt;0.05 DEGs</th><th>Mean Shift r</th><th>STRING Ridge r (Non-Oracle)</th><th>STRING+CG VCC Dec r</th><th>Oracle CG Dec r</th><th>Oracle Calibrated MLP r</th><th>STRING Dir@100</th></tr></thead><tbody>';
    rows.forEach(r => {{
      h += `<tr><td><b>${{r.perturbation}}</b></td><td>${{r.n_fdr05_degs}}</td><td>${{r.mean_shift_pearson}}</td><td style="color:var(--teal);font-weight:700">${{r.string_ridge_pearson}}</td><td>${{r.string_plus_cg_vcc_dec_pearson}}</td><td>${{r.cellgemma_dec_oracle_pearson}}</td><td style="color:var(--amber);font-weight:700">${{r.custom_mlp_oracle_pearson}}</td><td>${{r.string_ridge_dir100}}</td></tr>`;
    }});
    wrap.innerHTML = h + '</tbody></table>';
  }}
  document.getElementById('valSearch').addEventListener('input', e => renderValTable(e.target.value));
  renderValTable('');
}})();

// TAB 5: Atlases & Prompt Previewer
(function() {{
  document.getElementById('atlasCards').innerHTML = DATA.atlases.map(a => `
    <div class="card span-6" style="background:var(--surface2);">
      <h3>${{a.file}}</h3>
      <div style="font-size:12px;color:var(--muted);margin-bottom:8px;">
        <strong>${{a.n_cells.toLocaleString()}}</strong> cells × ${{a.n_vars.toLocaleString()}} vars (${{a.size_mb}} MB) ·
        CellGemma overlap: <b>${{a.overlap_cg.toLocaleString()}} (${{a.overlap_cg_pct}}%)</b> ·
        PIE VCC overlap: <b>${{a.overlap_pie.toLocaleString()}} (${{a.overlap_pie_pct}}%)</b>
      </div>
      <div style="font-size:12px;"><b>Top Stages:</b> ${{Object.entries(a.stages).slice(0,4).map(([k,v]) => `${{k}} (${{v.toLocaleString()}})`).join(', ')}}</div>
      <div style="font-size:12px;margin-top:4px;"><b>Top Tissues:</b> ${{Object.entries(a.tissues).slice(0,4).map(([k,v]) => `${{k}} (${{v.toLocaleString()}})`).join(', ')}}</div>
    </div>
  `).join('');

  const pLin = document.getElementById('promptLineage');
  const pPert = document.getElementById('promptPert');
  const pMeta = document.getElementById('promptMeta');
  const pBox = document.getElementById('promptPreview');

  const uniqLin = [...new Set(DATA.sample_prompts.map(x => x.lineage_id))];
  const uniqPert = [...new Set(DATA.sample_prompts.map(x => x.perturbation))];
  pLin.innerHTML = uniqLin.map(l => `<option value="${{l}}">${{l}}</option>`).join('');
  pPert.innerHTML = uniqPert.map(p => `<option value="${{p}}">${{p}}</option>`).join('');

  function showPrompt() {{
    const rec = DATA.sample_prompts.find(x => x.lineage_id === pLin.value && x.perturbation === pPert.value);
    if (!rec) {{ pMeta.textContent = ''; pBox.textContent = 'Prompt combination not sampled in preview.'; return; }}
    pMeta.textContent = `Lineage: ${{rec.lineage_id}} | Stage: ${{rec.top_stage}} | Perturbation: ${{rec.perturbation}} (${{rec.vcc_split}}) | Total Prompt Length: ${{rec.prompt_chars.toLocaleString()}} chars`;
    pBox.textContent = rec.prompt_preview;
  }}
  pLin.addEventListener('change', showPrompt);
  pPert.addEventListener('change', showPrompt);
  showPrompt();
}})();
</script>
</body>
</html>
"""

    out_path = OUTPUT_DIR / "project1_interactive_study.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote interactive comparative interface -> {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
