"""Step 1: Inspect, harmonize, and audit Project 1 datasets across CellGemma, VCC H1 hESCs, and CZ CELLxGENE developmental atlases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from cellgemma_utils import (
    ATLAS_DIR,
    CELLGEMMA_DIR,
    OUTPUT_DIR,
    PIE_VCC_DIR,
    load_kg_sentences,
    load_vcc_controls,
    load_vcc_decoder,
    reconstruct_from_ranked_genes,
)

# Master regulators of embryonic pluripotency, chromatin, and early organogenesis inside PIE_arc_vcc_25
DEV_REGULATORS = [
    "SOX2", "SALL4", "PRDM14", "FOXH1", "TET1", "DNMT1",
    "DOT1L", "EHMT1", "KDM1A", "KDM2B", "KAT2A",
    "SMARCA4", "SMARCA5", "SMARCB1", "SMARCE1", "PAXIP1",
    "TCF3", "TCF7L2", "PBX1", "SIX4", "GSK3B", "TGFBR2",
    "ACVR1B", "KDR", "EPHB4", "CXCL12", "CLDN6", "CLDN7",
]


def extract_gene_symbols(var_df: pd.DataFrame) -> tuple[str, list[str]]:
    """Detect the HGNC symbol column inside a CELLxGENE or generic AnnData `var` table."""
    for col in ("feature_name", "gene_symbols", "gene_symbol", "symbol", "gene_name"):
        if col in var_df.columns:
            vals = var_df[col].astype(str).str.upper().tolist()
            return col, vals
    return "var_names", var_df.index.astype(str).str.upper().tolist()


def summarize_col(obs_df: pd.DataFrame, candidates: tuple[str, ...], top_n: int = 8) -> dict[str, int]:
    """Return top value counts for the first matching metadata column."""
    for col in candidates:
        if col in obs_df.columns:
            vc = obs_df[col].astype(str).value_counts().head(top_n)
            return {str(k): int(v) for k, v in vc.items()}
    return {}


def inspect_h5ad_atlases(
    cellgemma_genes: set[str],
    vcc_genes: set[str],
) -> tuple[list[dict[str, Any]], dict[str, set[str]]]:
    """Inspect all developmental `.h5ad` files in memory-safe backed='r' mode."""
    records: list[dict[str, Any]] = []
    atlas_gene_sets: dict[str, set[str]] = {}

    for path in sorted(ATLAS_DIR.glob("*.h5ad")):
        adata = ad.read_h5ad(path, backed="r")
        n_obs, n_vars = adata.shape
        obs_cols = list(adata.obs.columns)
        gene_col, symbols = extract_gene_symbols(adata.var)
        sym_set = {s for s in symbols if s and s != "NAN"}
        atlas_gene_sets[path.name] = sym_set

        overlap_cg = len(sym_set & cellgemma_genes)
        overlap_vcc = len(sym_set & vcc_genes)
        dev_stages = summarize_col(
            adata.obs, ("development_stage", "stage", "age", "pcw", "developmental_stage"), top_n=10
        )
        tissues = summarize_col(
            adata.obs, ("tissue", "tissue_general", "organ", "Organ"), top_n=10
        )
        cell_types = summarize_col(
            adata.obs, ("cell_type", "Main_cluster_name", "celltype", "cluster", "leiden"), top_n=10
        )

        records.append(
            {
                "file": path.name,
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                "n_cells": int(n_obs),
                "n_vars": int(n_vars),
                "gene_symbol_source": gene_col,
                "unique_hgnc_symbols": len(sym_set),
                "overlap_cellgemma_vcc_genes": overlap_cg,
                "overlap_cellgemma_pct": round(100.0 * overlap_cg / max(1, len(cellgemma_genes)), 2),
                "overlap_pie_vcc_genes": overlap_vcc,
                "overlap_pie_vcc_pct": round(100.0 * overlap_vcc / max(1, len(vcc_genes)), 2),
                "obs_columns": obs_cols,
                "top_development_stages": dev_stages,
                "top_tissues": tissues,
                "top_cell_types": cell_types,
            }
        )
        adata.file.close()

    return records, atlas_gene_sets


def inspect_vcc_and_decoder(
    kg: dict[str, str],
) -> tuple[dict[str, Any], pd.DataFrame, set[str], set[str]]:
    """Inspect CellGemma VCC control baseline, PIE_arc_vcc_25 matrices, and Stage 2 decoder ceiling."""
    decoder, mean_deltas = load_vcc_decoder()
    vcc_ctrl = load_vcc_controls()
    cg_genes = [g.upper() for g in vcc_ctrl["genes"]]
    cg_gene_set = set(cg_genes)
    first_ctrl = np.asarray(vcc_ctrl["expression"], dtype=np.float32)
    mean_vec = np.array([mean_deltas[g] for g in cg_genes], dtype=np.float32)
    baseline = np.maximum(0.0, first_ctrl + mean_vec)

    meta = json.loads((PIE_VCC_DIR / "preprocessed" / "meta.json").read_text(encoding="utf-8"))
    pie_genes = [g.upper() for g in meta["genes"]]
    pie_gene_set = set(pie_genes)
    delta_p = np.load(PIE_VCC_DIR / "preprocessed" / "delta_p.npy")
    fdr = np.load(PIE_VCC_DIR / "preprocessed" / "fdr.npy")
    tested = np.load(PIE_VCC_DIR / "preprocessed" / "tested.npy")
    ctx_ids = np.load(PIE_VCC_DIR / "preprocessed" / "ctx_ids.npy")
    pert_ids = np.load(PIE_VCC_DIR / "preprocessed" / "pert_ids.npy")

    id_to_pert = {v: k for k, v in meta["pert_to_id"].items()}
    id_to_ctx = {v: k for k, v in meta["context_to_id"].items()}
    pie_gene_to_idx = {g: i for i, g in enumerate(pie_genes)}

    # Check Stage 2 ExpressionDecoder oracle ceiling on developmental regulators using ground-truth residual signs
    shared_genes = [g for g in cg_genes if g in pie_gene_to_idx]
    shared_cg_idx = [cg_genes.index(g) for g in shared_genes]
    shared_pie_idx = [pie_gene_to_idx[g] for g in shared_genes]

    reg_rows = []
    for row_i in range(meta["num_rows"]):
        pert = id_to_pert[int(pert_ids[row_i])]
        if pert not in DEV_REGULATORS:
            continue
        ctx = id_to_ctx[int(ctx_ids[row_i])]
        dp_row = delta_p[row_i]
        fdr_row = fdr[row_i]
        tst_row = tested[row_i]

        sig_mask = tst_row & (fdr_row < 0.05)
        n_sig = int(sig_mask.sum())

        # Oracle Stage 2 test: take top residual DEGs relative to CellGemma's VCC mean_delta_global on shared genes
        true_dp_shared = dp_row[shared_pie_idx]
        cg_mean_shared = mean_vec[shared_cg_idx]
        true_residual = true_dp_shared - cg_mean_shared
        up_order = np.argsort(true_residual)[::-1]
        down_order = np.argsort(true_residual)
        oracle_up = [shared_genes[j] for j in up_order[:100] if true_residual[j] > 0.05]
        oracle_down = [shared_genes[j] for j in down_order[:100] if true_residual[j] < -0.05]

        _, pred_lfc = reconstruct_from_ranked_genes(
            oracle_up, oracle_down, cg_genes, first_ctrl, baseline, decoder
        )
        pred_shared = pred_lfc[shared_cg_idx]
        valid = ~np.isnan(true_dp_shared) & (np.std(true_dp_shared) > 0)
        pearson_delta = float(np.corrcoef(pred_shared[valid], true_dp_shared[valid])[0, 1]) if valid.sum() > 2 else 0.0
        mean_shift_r = float(np.corrcoef(cg_mean_shared[valid], true_dp_shared[valid])[0, 1]) if valid.sum() > 2 else 0.0

        top_up_idx = np.argsort(dp_row)[::-1][:5]
        top_dn_idx = np.argsort(dp_row)[:5]

        reg_rows.append(
            {
                "perturbation": pert,
                "context": ctx,
                "has_string_kg_prior": pert in kg,
                "kg_partner_lines": len(kg[pert].splitlines()) - 1 if pert in kg else 0,
                "n_fdr05_degs": n_sig,
                "max_abs_delta_p": round(float(np.nanmax(np.abs(dp_row))), 4),
                "mean_shift_pearson_delta": round(mean_shift_r, 4),
                "oracle_stage2_decoder_pearson_delta": round(pearson_delta, 4),
                "top5_up_genes": ",".join(pie_genes[k] for k in top_up_idx),
                "top5_down_genes": ",".join(pie_genes[k] for k in top_dn_idx),
            }
        )

    reg_df = pd.DataFrame(reg_rows).sort_values(["context", "n_fdr05_degs"], ascending=[True, False])

    summary = {
        "cellgemma_vcc_gene_count": len(cg_genes),
        "cellgemma_vcc_control_source": "PIE_arc_vcc_25/preprocessed/ctrl_means.npy (ARC_H1)",
        "cellgemma_vcc_cell_line": vcc_ctrl.get("cell_line_id"),
        "pie_vcc_gene_count": len(pie_genes),
        "pie_vcc_total_rows": int(meta["num_rows"]),
        "pie_vcc_contexts": meta["context_to_id"],
        "shared_cg_and_pie_genes": len(shared_genes),
        "kg_genes_available": len(kg),
        "dev_regulators_found_in_pie_vcc": len(reg_df),
        "mean_shift_avg_pearson_on_dev_regs": round(float(reg_df["mean_shift_pearson_delta"].mean()), 4),
        "oracle_decoder_avg_pearson_on_dev_regs": round(
            float(reg_df["oracle_stage2_decoder_pearson_delta"].mean()), 4
        ),
    }
    return summary, reg_df, cg_gene_set, pie_gene_set


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    kg = load_kg_sentences()
    vcc_summary, reg_df, cg_gene_set, pie_gene_set = inspect_vcc_and_decoder(kg)
    atlas_records, atlas_gene_sets = inspect_h5ad_atlases(cg_gene_set, pie_gene_set)

    # Intersection of genes present across CellGemma VCC + PIE_arc_vcc_25 + all 8 developmental atlases
    common_all = set(cg_gene_set) & set(pie_gene_set)
    for gset in atlas_gene_sets.values():
        common_all &= gset

    audit = {
        "vcc_summary": vcc_summary,
        "common_hgnc_genes_across_all_datasets": len(common_all),
        "developmental_atlases": atlas_records,
    }

    (OUTPUT_DIR / "project1_data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    reg_df.to_csv(OUTPUT_DIR / "vcc_developmental_regulators.csv", index=False)
    pd.DataFrame(atlas_records).to_csv(OUTPUT_DIR / "developmental_atlases_summary.csv", index=False)
    (OUTPUT_DIR / "common_hgnc_genes.txt").write_text("\n".join(sorted(common_all)), encoding="utf-8")

    print("=== PROJECT 1 DATA AUDIT COMPLETE ===")
    print(json.dumps(vcc_summary, indent=2))
    print(f"Common HGNC genes across CellGemma VCC + PIE_arc_vcc_25 + all 8 atlases: {len(common_all)}")
    for r in atlas_records:
        print(
            f"- {r['file']}: {r['n_cells']:,} cells x {r['n_vars']:,} vars | "
            f"CG overlap={r['overlap_cellgemma_vcc_genes']:,} ({r['overlap_cellgemma_pct']}%) | "
            f"PIE overlap={r['overlap_pie_vcc_genes']:,} ({r['overlap_pie_vcc_pct']}%)"
        )


if __name__ == "__main__":
    main()
