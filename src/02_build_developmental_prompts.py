"""Step 2: Build raw-count micro-pseudobulks across all 8 developmental atlases,
normalize identically to CellGemma/VCC (CP10k + log1p), quantify baseline divergence
from H1 hESCs, and emit ready-to-run CellGemma Stage 1 prompt batches.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anndata as ad
import h5py
import numpy as np
import pandas as pd

from cellgemma_utils import (
    ATLAS_DIR,
    OUTPUT_DIR,
    build_prompt,
    load_kg_sentences,
    load_vcc_controls,
    load_vcc_decoder,
)

# Representative developmental targets (atlas file -> list of (tissue_filter_or_None, cell_type_label, target_label))
LINEAGE_TARGETS: dict[str, list[tuple[str | None, str, str]]] = {
    "human_embryonic_meninges_neural_crest_5_13pcw_6465cells.h5ad": [
        (None, "neural crest cell", "Embryo_NeuralCrest"),
        (None, "Schwann cell precursor", "Embryo_SchwannPrecursor"),
        (None, "neuroblast (sensu Vertebrata)", "Embryo_NC_Neuroblast"),
    ],
    "human_embryonic_meninges_neural_5_13pcw_9286cells.h5ad": [
        (None, "neural progenitor cell", "Embryo_NeuralProgenitor"),
        (None, "radial glial cell", "Embryo_RadialGlia"),
        (None, "neuron", "Embryo_MeningesNeuron"),
    ],
    "human_embryonic_limb_125955cells.h5ad": [
        ("forelimb", "mesenchymal cell", "Embryo_Forelimb_Mesenchyme"),
        ("hindlimb", "chondrocyte", "Embryo_Hindlimb_Chondrocyte"),
        ("hindlimb", "skeletal muscle myoblast", "Embryo_Limb_Myoblast"),
        ("hindlimb", "osteoblast", "Embryo_Limb_Osteoblast"),
    ],
    "human_embryonic_female_gonad_21049cells.h5ad": [
        ("ovary", "germ cell", "Embryo_Female_GermCell"),
        ("ovary", "pre-granulosa cell", "Embryo_Ovary_PreGranulosa"),
        ("mesonephros", "stromal cell", "Embryo_Female_Mesonephros_Stroma"),
    ],
    "human_embryonic_male_gonad_31749cells.h5ad": [
        ("testis", "germ cell", "Embryo_Male_GermCell"),
        ("testis", "Sertoli cell", "Embryo_Testis_Sertoli"),
        ("epididymis", "epithelial cell", "Embryo_Epididymis_Epithelium"),
    ],
    "human_fetal_kidney_12275cells.h5ad": [
        ("kidney", "podocyte", "Fetal_Kidney_Podocyte"),
        ("kidney", "mesonephric nephron tubule epithelial cell", "Fetal_Kidney_NephronTubule"),
        ("kidney", "kidney interstitial cell", "Fetal_Kidney_Interstitial"),
    ],
    "human_fetal_lung_all_71752cells.h5ad": [
        ("lung", "epithelial cell of lung", "Fetal_Lung_Epithelium"),
        ("lung", "fibroblast of lung", "Fetal_Lung_Fibroblast"),
        ("lung", "lung multiciliated epithelial cell", "Fetal_Lung_Multiciliated"),
    ],
    "cao_human_fetal_1M_subset.h5ad": [
        ("telencephalon", "glutamatergic neuron", "Cao_Fetal_Telencephalon_GlutNeuron"),
        ("cerebellum", "Purkinje cell", "Cao_Fetal_Cerebellum_Purkinje"),
        ("heart", None, "Cao_Fetal_Heart_All"),
        ("liver", None, "Cao_Fetal_Liver_All"),
        ("adrenal gland", "cortical cell of adrenal gland", "Cao_Fetal_Adrenal_Cortical"),
        ("intestine", None, "Cao_Fetal_Intestine_All"),
        ("pancreas", None, "Cao_Fetal_Pancreas_All"),
        ("eye", None, "Cao_Fetal_Eye_All"),
    ],
}

# Representative developmental & chromatin CRISPRi perturbations from PIE_arc_vcc_25
PROMPT_PERTURBATIONS = [
    ("SOX2", "ARC_H1_train"),
    ("PRDM14", "ARC_H1_train"),
    ("SALL4", "ARC_H1_train"),
    ("DOT1L", "ARC_H1_val"),
    ("PAXIP1", "ARC_H1_val"),
    ("SMARCB1", "ARC_H1_val"),
    ("EHMT1", "ARC_H1_val"),
    ("TCF7L2", "ARC_H1_val"),
]


def get_gene_symbols_for_raw_or_x(adata: ad.AnnData) -> tuple[str, list[str]]:
    """Read gene symbols corresponding to the raw-count matrix (raw.var if raw exists, else var)."""
    var_df = adata.raw.var if adata.raw is not None else adata.var
    for col in ("feature_name", "gene_symbols", "gene_symbol", "symbol", "gene_name"):
        if col in var_df.columns:
            return ("raw/X" if adata.raw is not None else "X"), var_df[col].astype(str).str.upper().tolist()
    return ("raw/X" if adata.raw is not None else "X"), var_df.index.astype(str).str.upper().tolist()


def sum_csr_rows_h5(h5_path: Path, group_name: str, row_indices: np.ndarray, n_vars: int) -> np.ndarray:
    """Memory-safe sparse CSR/dense row summation from HDF5 without loading full X into RAM."""
    acc = np.zeros(n_vars, dtype=np.float64)
    with h5py.File(h5_path, "r") as f:
        grp = f[group_name]
        if isinstance(grp, h5py.Dataset):
            # Dense matrix stored directly
            for i in row_indices:
                acc += grp[int(i), :]
            return acc

        encoding = grp.attrs.get("encoding-type", "")
        if isinstance(encoding, bytes):
            encoding = encoding.decode("utf-8")

        if "csc" in str(encoding).lower():
            # Rare CSC matrix: fallback via AnnData slice on selected rows
            raise ValueError(f"{h5_path.name}:{group_name} is CSC; handled by AnnData slice.")

        indptr = grp["indptr"][:]
        indices_ds = grp["indices"]
        data_ds = grp["data"]
        for i in row_indices:
            start, end = int(indptr[int(i)]), int(indptr[int(i) + 1])
            if end > start:
                idx = indices_ds[start:end]
                val = data_ds[start:end]
                np.add.at(acc, idx, val)
    return acc


def map_and_normalize_to_cg(
    counts_vec: np.ndarray,
    src_symbols: list[str],
    cg_gene_to_idx: dict[str, int],
    n_cg_genes: int,
) -> np.ndarray:
    """Map raw counts to CellGemma's 18,080 HGNC space, CP10k-normalize, and apply log1p."""
    # First normalize over the full raw transcriptome (CP10k), then log1p, matching PIE/CellGemma
    total = float(counts_vec.sum())
    if total <= 0:
        return np.zeros(n_cg_genes, dtype=np.float32)
    norm_log1p = np.log1p(counts_vec * (10000.0 / total))

    out = np.zeros(n_cg_genes, dtype=np.float32)
    seen = np.zeros(n_cg_genes, dtype=bool)
    for src_i, sym in enumerate(src_symbols):
        cg_i = cg_gene_to_idx.get(sym)
        if cg_i is not None:
            if not seen[cg_i]:
                out[cg_i] = float(norm_log1p[src_i])
                seen[cg_i] = True
            else:
                out[cg_i] = max(out[cg_i], float(norm_log1p[src_i]))
    return out


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _, mean_deltas = load_vcc_decoder()
    vcc_ctrl = load_vcc_controls()
    kg = load_kg_sentences()

    cg_genes = [g.upper() for g in vcc_ctrl["genes"]]
    cg_gene_to_idx = {g: i for i, g in enumerate(cg_genes)}
    h1_ctrl = np.asarray(vcc_ctrl["expression"], dtype=np.float32)
    mean_vec = np.array([mean_deltas[g] for g in cg_genes], dtype=np.float32)

    h1_top1k = {cg_genes[i] for i in np.argsort(h1_ctrl)[::-1][:1000] if h1_ctrl[i] > 0}
    rng = np.random.default_rng(42)

    pseudobulk_matrix: list[np.ndarray] = [h1_ctrl]
    meta_rows: list[dict[str, Any]] = [
        {
            "lineage_id": "H1_hESC_Control",
            "source_file": "PIE_arc_vcc_25/ctrl_means.npy",
            "tissue": "H1_hESC_pluripotent",
            "cell_type": "H1_embryonic_stem_cell",
            "top_stage": "pre-implantation_epiblast_hESC",
            "n_sampled_cells": 38176,
            "pearson_vs_H1": 1.0,
            "cosine_vs_H1": 1.0,
            "top1k_jaccard_vs_H1": 1.0,
            "POU5F1_expr": round(float(h1_ctrl[cg_gene_to_idx["POU5F1"]]), 4),
            "SOX2_expr": round(float(h1_ctrl[cg_gene_to_idx["SOX2"]]), 4),
            "PAX6_expr": round(float(h1_ctrl[cg_gene_to_idx.get("PAX6", 0)]), 4),
            "SOX10_expr": round(float(h1_ctrl[cg_gene_to_idx.get("SOX10", 0)]), 4),
        }
    ]

    prompts_written = 0
    prompt_lines: list[str] = []
    preview_blocks: list[str] = []

    for fname, targets in LINEAGE_TARGETS.items():
        h5_path = ATLAS_DIR / fname
        adata = ad.read_h5ad(h5_path, backed="r")
        obs = adata.obs
        matrix_group, src_symbols = get_gene_symbols_for_raw_or_x(adata)
        n_src_vars = len(src_symbols)

        for tissue_flt, cell_flt, lineage_id in targets:
            mask = np.ones(len(obs), dtype=bool)
            if tissue_flt is not None and "tissue" in obs.columns:
                mask &= obs["tissue"].astype(str).to_numpy() == tissue_flt
            if cell_flt is not None and "cell_type" in obs.columns:
                mask &= obs["cell_type"].astype(str).to_numpy() == cell_flt

            cand_idx = np.where(mask)[0]
            if len(cand_idx) == 0:
                print(f"[WARN] No cells matched for {lineage_id} in {fname}")
                continue

            sample_n = min(300, len(cand_idx))
            sampled_idx = np.sort(rng.choice(cand_idx, size=sample_n, replace=False))
            stages = (
                obs.iloc[sampled_idx]["development_stage"].astype(str).value_counts().head(2).to_dict()
                if "development_stage" in obs.columns
                else {}
            )
            top_stage = "; ".join(f"{k} ({v})" for k, v in stages.items())

            adata.file.close()
            try:
                raw_sum = sum_csr_rows_h5(h5_path, matrix_group, sampled_idx, n_src_vars)
            except ValueError:
                adata_tmp = ad.read_h5ad(h5_path, backed="r")
                sub = adata_tmp.raw[sampled_idx].X if adata_tmp.raw is not None else adata_tmp[sampled_idx].X
                raw_sum = np.asarray(sub.sum(axis=0)).ravel().astype(np.float64)
                adata_tmp.file.close()
            adata = ad.read_h5ad(h5_path, backed="r")
            obs = adata.obs

            expr_vec = map_and_normalize_to_cg(raw_sum, src_symbols, cg_gene_to_idx, len(cg_genes))
            pseudobulk_matrix.append(expr_vec)

            # Divergence metrics vs H1 hESC control
            pearson_h1 = float(np.corrcoef(expr_vec, h1_ctrl)[0, 1])
            cos_h1 = cosine_sim(expr_vec, h1_ctrl)
            lin_top1k = {cg_genes[i] for i in np.argsort(expr_vec)[::-1][:1000] if expr_vec[i] > 0}
            jacc = len(lin_top1k & h1_top1k) / max(1, len(lin_top1k | h1_top1k))

            meta_rows.append(
                {
                    "lineage_id": lineage_id,
                    "source_file": fname,
                    "tissue": tissue_flt or "all",
                    "cell_type": cell_flt or "all",
                    "top_stage": top_stage,
                    "n_sampled_cells": int(sample_n),
                    "pearson_vs_H1": round(pearson_h1, 4),
                    "cosine_vs_H1": round(cos_h1, 4),
                    "top1k_jaccard_vs_H1": round(jacc, 4),
                    "POU5F1_expr": round(float(expr_vec[cg_gene_to_idx["POU5F1"]]), 4),
                    "SOX2_expr": round(float(expr_vec[cg_gene_to_idx["SOX2"]]), 4),
                    "PAX6_expr": round(float(expr_vec[cg_gene_to_idx["PAX6"]]), 4) if "PAX6" in cg_gene_to_idx else 0.0,
                    "SOX10_expr": round(float(expr_vec[cg_gene_to_idx["SOX10"]]), 4) if "SOX10" in cg_gene_to_idx else 0.0,
                }
            )

            # Generate CellGemma Stage 1 prompts pairing this developmental lineage with VCC perturbations
            baseline = np.maximum(0.0, expr_vec + mean_vec)
            for pert_gene, split_tag in PROMPT_PERTURBATIONS:
                kg_text = kg.get(pert_gene, pert_gene).strip()
                pert_text = f"Gene knockdown: {kg_text}"
                prompt_str = build_prompt(pert_text, cg_genes, expr_vec, baseline, k=1000)
                rec = {
                    "lineage_id": lineage_id,
                    "source_file": fname,
                    "top_stage": top_stage,
                    "perturbation": pert_gene,
                    "vcc_split": split_tag,
                    "prompt": prompt_str,
                }
                prompt_lines.append(json.dumps(rec))
                prompts_written += 1

                if len(preview_blocks) < 3 and pert_gene in ("DOT1L", "SOX2"):
                    preview_blocks.append(
                        f"=== {lineage_id} | Perturbation: {pert_gene} ({split_tag}) ===\n"
                        f"{prompt_str[:1100]}\n... [truncated total length={len(prompt_str)} chars]\n"
                    )

        adata.file.close()

    df_meta = pd.DataFrame(meta_rows)
    df_meta.to_csv(OUTPUT_DIR / "lineage_vs_h1_divergence.csv", index=False)
    np.savez_compressed(
        OUTPUT_DIR / "developmental_pseudobulks.npz",
        X=np.vstack(pseudobulk_matrix).astype(np.float32),
        genes=np.array(cg_genes),
        lineage_ids=df_meta["lineage_id"].to_numpy(),
    )
    (OUTPUT_DIR / "developmental_perturbation_prompts.jsonl").write_text(
        "\n".join(prompt_lines) + "\n", encoding="utf-8"
    )
    (OUTPUT_DIR / "developmental_prompts_preview.txt").write_text(
        "\n".join(preview_blocks), encoding="utf-8"
    )

    print(f"=== BUILT {len(df_meta) - 1} DEVELOPMENTAL LINEAGE PSEUDOBULKS & {prompts_written} CELLGEMMA PROMPTS ===")
    print(df_meta[["lineage_id", "pearson_vs_H1", "top1k_jaccard_vs_H1", "POU5F1_expr", "SOX2_expr", "SOX10_expr"]].to_string(index=False))


if __name__ == "__main__":
    main()
