"""Step 5: Build a self-contained interactive HTML dashboard visualizing all Project 1 results."""

from __future__ import annotations

import json
import pandas as pd

from cellgemma_utils import OUTPUT_DIR


def main() -> None:
    pca_df = pd.read_csv(OUTPUT_DIR / "developmental_manifold_pca2d.csv")
    div_df = pd.read_csv(OUTPUT_DIR / "lineage_vs_h1_divergence.csv")
    prog_df = pd.read_csv(OUTPUT_DIR / "developmental_program_shifts.csv")
    e2e_df = pd.read_csv(OUTPUT_DIR / "non_oracle_e2e_benchmark_val44.csv")
    oracle_df = pd.read_csv(OUTPUT_DIR / "vcc_decoder_benchmark_val44.csv")
    drivers_df = pd.read_csv(OUTPUT_DIR / "top_fate_driving_perturbations.csv")

    payload = {
        "pca": pca_df.to_dict(orient="records"),
        "divergence": div_df.to_dict(orient="records"),
        "programs": prog_df.to_dict(orient="records"),
        "drivers": drivers_df.to_dict(orient="records"),
        "benchmarks": {
            "mean_shift_pearson": round(float(e2e_df["mean_shift_pearson"].mean()), 4),
            "string_ridge_pearson": round(float(e2e_df["string_ridge_pearson"].mean()), 4),
            "string_cg_dec_pearson": round(float(e2e_df["string_plus_cg_vcc_dec_pearson"].mean()), 4),
            "string_cal_mlp_pearson": round(float(e2e_df["string_plus_cal_mlp_pearson"].mean()), 4),
            "oracle_cg_dec_pearson": round(float(oracle_df["cellgemma_dec_oracle_pearson"].mean()), 4),
            "oracle_cal_mlp_pearson": round(float(oracle_df["custom_mlp_oracle_pearson"].mean()), 4),
            "mean_shift_overlap50": round(float(e2e_df["mean_shift_overlap50"].mean()), 4),
            "string_ridge_overlap50": round(float(e2e_df["string_ridge_overlap50"].mean()), 4),
            "oracle_cg_overlap50": round(float(oracle_df["cellgemma_dec_overlap50"].mean()), 4),
            "oracle_cal_overlap50": round(float(oracle_df["custom_mlp_overlap50"].mean()), 4),
        },
        "top_val_perts": oracle_df.head(15).to_dict(orient="records"),
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Project 1 — CellGemma Developmental &amp; Embryonic Perturbation Dashboard</title>
<style>
  :root {{
    --bg: #0b1020; --card: #121933; --border: #253059; --text: #e8ecf8;
    --muted: #9aa7cc; --accent: #5eead4; --blue: #60a5fa; --amber: #fbbf24; --rose: #fb7185;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: Inter, Segoe UI, system-ui, sans-serif; background: var(--bg); color: var(--text); padding: 24px; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; }}
  p.sub {{ margin: 0 0 20px; color: var(--muted); font-size: 14px; }}
  .grid {{ display: grid; grid-template-columns: repeat(12, 1fr); gap: 16px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }}
  .span-12 {{ grid-column: span 12; }} .span-7 {{ grid-column: span 7; }} .span-5 {{ grid-column: span 5; }} .span-6 {{ grid-column: span 6; }}
  .kpis {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 16px; }}
  .kpi {{ background: #162044; border: 1px solid var(--border); border-radius: 10px; padding: 12px; }}
  .kpi .lbl {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .05em; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; color: var(--accent); }}
  .kpi .sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  h2 {{ font-size: 16px; margin: 0 0 10px; color: #f8fafc; }}
  svg {{ width: 100%; height: auto; background: #0d142b; border-radius: 8px; border: 1px solid #1e294f; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ padding: 6px 8px; border-bottom: 1px solid #1e294f; text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; position: sticky; top: 0; background: var(--card); }}
  .scroll {{ max-height: 360px; overflow: auto; }}
  .pill {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .pos {{ background: rgba(94, 234, 212, .15); color: var(--accent); }}
  .neg {{ background: rgba(251, 113, 133, .15); color: var(--rose); }}
  .legend {{ display: flex; gap: 14px; font-size: 12px; color: var(--muted); margin-top: 8px; flex-wrap: wrap; }}
  .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; margin-right: 5px; }}
  #tip {{ position: fixed; pointer-events: none; background: #090d1a; border: 1px solid var(--accent); padding: 8px 10px; border-radius: 8px; font-size: 12px; display: none; z-index: 99; max-width: 280px; }}
  @media (max-width: 1024px) {{ .span-7, .span-5, .span-6 {{ grid-column: span 12; }} .kpis {{ grid-template-columns: repeat(2, 1fr); }} }}
</style>
</head>
<body>
<h1>Project 1: CellGemma Human Embryonic &amp; Organ Developmental Perturbation Atlas</h1>
<p class="sub">Bridging Arc Institute VCC H1 hESC CRISPRi (190 perturbations, 12,286 genes) with 8 CZ CELLxGENE human embryonic &amp; fetal organ atlases (1.28M cells; 10,956 universal genes)</p>

<div class="kpis">
  <div class="kpi"><div class="lbl">Developmental Cells</div><div class="val">1,279,819</div><div class="sub">8 atlases (CS15 to 22 wpf)</div></div>
  <div class="kpi"><div class="lbl">Universal HGNC Genes</div><div class="val">10,956</div><div class="sub">All 8 atlases + VCC + CellGemma</div></div>
  <div class="kpi"><div class="lbl">STRING Non-Oracle r</div><div class="val">0.1479</div><div class="sub">Beats Mean Shift (0.1379) on 44 unseen</div></div>
  <div class="kpi"><div class="lbl">Stage-2 Oracle Ceiling</div><div class="val">0.5006</div><div class="sub">Calibrated MLP vs 0.2474 shipped VCC</div></div>
  <div class="kpi"><div class="lbl">Stage-1 GPU Prompts</div><div class="val">240</div><div class="sub">30 lineages x 8 VCC KDs ready for Colab</div></div>
</div>

<div class="grid">
  <div class="card span-7">
    <h2>1. 2D Developmental PCA Manifold (51.5% Variance) + H1 CRISPRi Endpoints</h2>
    <svg id="pcaPlot" viewBox="0 0 760 440"></svg>
    <div class="legend">
      <span><span class="dot" style="background:#fbbf24"></span>H1 hESC Control</span>
      <span><span class="dot" style="background:#60a5fa"></span>Embryonic / Fetal Organ Lineage (30)</span>
      <span><span class="dot" style="background:#fb7185"></span>H1 CRISPRi Perturbed Endpoint</span>
    </div>
  </div>

  <div class="card span-5">
    <h2>2. Held-Out ARC_H1_VAL (44 Unseen Knockdowns) Benchmark</h2>
    <svg id="benchPlot" viewBox="0 0 520 330"></svg>
    <p style="font-size:12px;color:var(--muted);margin:10px 0 0;">
      <strong>Insight:</strong> With exact gene rankings, re-calibrating the MLP to <code>ARC_H1</code> CP10k doubles Pearson Δ (<code>0.2474 → 0.5006</code>).
      With noisy non-oracle STRING-KG rankings (<code>63.3%</code> dir acc), CellGemma's conservative decoder (<code>0.1271</code>) resists noise amplification better than an unpenalized MLP (<code>0.0606</code>).
    </p>
  </div>

  <div class="card span-12">
    <h2>3. Developmental Gene-Program Shifts (Mean Δlog1p by H1 CRISPRi Knockdown)</h2>
    <div id="progHeatmap" class="scroll"></div>
  </div>

  <div class="card span-6">
    <h2>4. Lineage Marker Divergence vs. H1 hESC Control</h2>
    <div class="scroll" id="divTable"></div>
  </div>

  <div class="card span-6">
    <h2>5. Top Lineage Fate-Activating &amp; Repressing H1 Knockdowns</h2>
    <div class="scroll" id="driverTable"></div>
  </div>
</div>

<div id="tip"></div>

<script>
const DATA = {json.dumps(payload)};
const tip = document.getElementById('tip');
function showTip(e, html) {{
  tip.innerHTML = html; tip.style.display = 'block';
  tip.style.left = Math.min(window.innerWidth - 290, e.clientX + 12) + 'px';
  tip.style.top = (e.clientY + 12) + 'px';
}}
function hideTip() {{ tip.style.display = 'none'; }}

// 1. PCA Scatter
(function() {{
  const svg = document.getElementById('pcaPlot');
  const pts = DATA.pca;
  const xs = pts.map(p => p.pc1), ys = pts.map(p => p.pc2);
  const minX = Math.min(...xs) - 5, maxX = Math.max(...xs) + 5;
  const minY = Math.min(...ys) - 5, maxY = Math.max(...ys) + 5;
  const W = 760, H = 440, P = 45;
  const sx = x => P + ((x - minX) / (maxX - minX)) * (W - 2*P);
  const sy = y => H - P - ((y - minY) / (maxY - minY)) * (H - 2*P);
  const h1 = pts.find(p => p.kind === 'hESC_Control');

  let out = `<line x1="${{P}}" y1="${{sy(0)}}" x2="${{W-P}}" y2="${{sy(0)}}" stroke="#1e294f" stroke-dasharray="4"/>`;
  out += `<line x1="${{sx(0)}}" y1="${{P}}" x2="${{sx(0)}}" y2="${{H-P}}" stroke="#1e294f" stroke-dasharray="4"/>`;
  out += `<text x="${{W/2}}" y="${{H-10}}" fill="#9aa7cc" font-size="11" text-anchor="middle">PC1 (32.13% variance)</text>`;
  out += `<text x="16" y="${{H/2}}" fill="#9aa7cc" font-size="11" text-anchor="middle" transform="rotate(-90 16 ${{H/2}})">PC2 (19.33% variance)</text>`;

  // Trajectory arrows from H1 to perturbed endpoints
  pts.filter(p => p.kind === 'Perturbed_H1_Endpoint').forEach(p => {{
    out += `<line x1="${{sx(h1.pc1)}}" y1="${{sy(h1.pc2)}}" x2="${{sx(p.pc1)}}" y2="${{sy(p.pc2)}}" stroke="rgba(251,113,133,0.45)" stroke-width="1.5"/>`;
  }});

  pts.forEach((p, idx) => {{
    const cx = sx(p.pc1), cy = sy(p.pc2);
    const col = p.kind === 'hESC_Control' ? '#fbbf24' : (p.kind === 'Perturbed_H1_Endpoint' ? '#fb7185' : '#60a5fa');
    const r = p.kind === 'hESC_Control' ? 8 : (p.kind === 'Perturbed_H1_Endpoint' ? 5.5 : 5);
    out += `<circle cx="${{cx}}" cy="${{cy}}" r="${{r}}" fill="${{col}}" stroke="#0b1020" stroke-width="1.2" data-idx="${{idx}}" style="cursor:pointer"/>`;
    if (p.kind === 'hESC_Control' || p.node.includes('NeuralCrest') || p.node.includes('Kidney_Podocyte') || p.node.includes('Limb_Mesenchyme') || p.node.includes('Female_GermCell') || p.node.includes('Cao_Fetal_Heart') || p.node.includes('Cao_Fetal_Telencephalon') || p.node === 'H1+DOT1L_KD' || p.node === 'H1+PRDM14_KD') {{
      out += `<text x="${{cx+8}}" y="${{cy+3}}" fill="#dbeafe" font-size="10">${{p.node.replace('Cao_Fetal_','').replace('Embryo_','')}}</text>`;
    }}
  }});
  svg.innerHTML = out;
  svg.querySelectorAll('circle').forEach(c => {{
    c.addEventListener('mousemove', e => {{
      const p = pts[+c.dataset.idx];
      showTip(e, `<b>${{p.node}}</b><br/>Type: ${{p.kind}}<br/>PC1=${{p.pc1}}, PC2=${{p.pc2}}<br/>Source: ${{p.source_file}}`);
    }});
    c.addEventListener('mouseleave', hideTip);
  }});
}})();

// 2. Benchmark Bars
(function() {{
  const b = DATA.benchmarks;
  const items = [
    ['Mean Shift Baseline (Non-Oracle)', b.mean_shift_pearson, '#9aa7cc'],
    ['STRING-KG Ridge (Non-Oracle)', b.string_ridge_pearson, '#5eead4'],
    ['STRING + CellGemma VCC Dec (Non-Oracle)', b.string_cg_dec_pearson, '#60a5fa'],
    ['STRING + Calibrated MLP (Non-Oracle)', b.string_cal_mlp_pearson, '#fb7185'],
    ['Pretrained CellGemma VCC Dec (Oracle)', b.oracle_cg_dec_pearson, '#60a5fa'],
    ['Calibrated ARC_H1 MLP Dec (Oracle)', b.oracle_cal_mlp_pearson, '#fbbf24']
  ];
  const svg = document.getElementById('benchPlot');
  let html = '';
  items.forEach((it, i) => {{
    const y = 26 + i * 48;
    const w = Math.max(4, it[1] * 300);
    html += `<text x="12" y="${{y}}" fill="#e8ecf8" font-size="11">${{it[0]}}</text>`;
    html += `<rect x="12" y="${{y+7}}" width="${{w}}" height="18" rx="4" fill="${{it[2]}}"/>`;
    html += `<text x="${{18+w}}" y="${{y+20}}" fill="#e8ecf8" font-size="11" font-weight="700">${{it[1].toFixed(4)}}</text>`;
  }});
  svg.innerHTML = html;
}})();

// 3. Gene-Program Heatmap Table
(function() {{
  const progs = Object.keys(DATA.programs[0]).filter(k => k !== 'perturbation' && k !== 'context');
  let h = '<table><thead><tr><th>Perturbation</th><th>Split</th>' + progs.map(p => `<th>${{p.replace(/_/g,' ')}}</th>`).join('') + '</tr></thead><tbody>';
  DATA.programs.forEach(r => {{
    h += `<tr><td><b>${{r.perturbation}}</b></td><td>${{r.context}}</td>`;
    progs.forEach(p => {{
      const v = r[p];
      const alpha = Math.min(0.85, Math.abs(v) * 2.2);
      const bg = v >= 0 ? `rgba(94,234,212,${{alpha}})` : `rgba(251,113,133,${{alpha}})`;
      h += `<td style="background:${{bg}};color:${{alpha>0.45?'#06101f':'#e8ecf8'}};font-weight:600">${{v>=0?'+':''}}${{v.toFixed(4)}}</td>`;
    }});
    h += '</tr>';
  }});
  h += '</tbody></table>';
  document.getElementById('progHeatmap').innerHTML = h;
}})();

// 4. Divergence Table
(function() {{
  let h = '<table><thead><tr><th>Lineage</th><th>Pearson vs H1</th><th>Top1k Jaccard</th><th>POU5F1</th><th>SOX2</th><th>SOX10</th></tr></thead><tbody>';
  DATA.divergence.forEach(r => {{
    h += `<tr><td><b>${{r.lineage_id}}</b></td><td>${{r.pearson_vs_H1}}</td><td>${{r.top1k_jaccard_vs_H1}}</td><td>${{r.POU5F1_expr}}</td><td>${{r.SOX2_expr}}</td><td>${{r.SOX10_expr}}</td></tr>`;
  }});
  h += '</tbody></table>';
  document.getElementById('divTable').innerHTML = h;
}})();

// 5. Drivers Table
(function() {{
  let h = '<table><thead><tr><th>Developmental Lineage</th><th>Top Activating Knockdowns</th><th>Top Repressing Knockdowns</th></tr></thead><tbody>';
  DATA.drivers.forEach(r => {{
    h += `<tr><td><b>${{r.lineage_id}}</b></td><td><span class="pill pos">${{r.top_activating_kds}}</span></td><td><span class="pill neg">${{r.top_repressing_kds}}</span></td></tr>`;
  }});
  h += '</tbody></table>';
  document.getElementById('driverTable').innerHTML = h;
}})();
</script>
</body>
</html>
"""

    out_path = OUTPUT_DIR / "project1_developmental_atlas_dashboard.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote interactive dashboard -> {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
