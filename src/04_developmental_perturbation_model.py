"""Step 4: Project 1 Modeling & Developmental Validation Pipeline.
1. Cross-assay common-gene (10,956 HGNC) re-normalization comparison vs. raw atlas CP10k.
2. Non-oracle End-to-End STRING-v2023 KG + Calibrated Stage-2 Decoder benchmark on 44 held-out ARC_H1_VAL perturbations.
3. 2D Developmental PCA manifold + CRISPRi perturbation fate vectors.
4. Curated developmental gene-program shifts across H1 hESCs & 30 embryonic/fetal organ lineages.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from cellgemma_utils import (
    OUTPUT_DIR,
    PIE_VCC_DIR,
    load_kg_sentences,
    load_vcc_controls,
    load_vcc_decoder,
    reconstruct_from_ranked_genes,
)

DEV_GENE_PROGRAMS: dict[str, list[str]] = {
    "Pluripotency_Epiblast": ["POU5F1", "NANOG", "SOX2", "SALL4", "PRDM14", "DPPA4", "ESRG", "DNMT3B", "TDGF1", "ZFP42"],
    "Neural_Crest_EMT": ["SOX10", "FOXD3", "PAX3", "TWIST1", "SNAI2", "NGFR", "MPZ", "PLP1", "ERBB3", "TFAP2A"],
    "Neuroectoderm_CNS": ["PAX6", "SOX1", "OTX2", "HES5", "NES", "TUBB3", "DCX", "ASCL1", "FABP7", "EMX2"],
    "Limb_Mesoderm_Skeletal": ["PRRX1", "TBX5", "TBX4", "SOX9", "COL2A1", "ACAN", "RUNX2", "SP7", "MYOD1", "MYOG"],
    "Renal_Nephrogenesis": ["SIX2", "WT1", "NPHS1", "NPHS2", "PODXL", "PAX2", "LHX1", "EYA1", "CDH16", "AQP1"],
    "Lung_Endoderm_Epithelium": ["NKX2-1", "FOXA2", "SOX9", "SFTPC", "SFTPB", "SCGB1A1", "FOXJ1", "EPCAM", "KRT18", "CLDN6"],
    "Germ_Cell_Lineage": ["DDX4", "DAZL", "NANOS3", "TFAP2C", "PRDM1", "DPPA3", "KIT", "POU5F1", "SYCP3", "MAEL"],
}


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    mask = ~np.isnan(a) & ~np.isnan(b)
    if mask.sum() < 3:
        return 0.0
    av, bv = a[mask], b[mask]
    if np.std(av) == 0.0 or np.std(bv) == 0.0:
        return 0.0
    return float(np.corrcoef(av, bv)[0, 1])


def overlap_at_k(pred: np.ndarray, true: np.ndarray, k: int = 50) -> float:
    valid = ~np.isnan(pred) & ~np.isnan(true)
    pv, tv = pred[valid], true[valid]
    if len(pv) < k:
        return 0.0
    return float(len(set(np.argsort(np.abs(pv))[::-1][:k]) & set(np.argsort(np.abs(tv))[::-1][:k])) / k)


def direction_accuracy(pred: np.ndarray, true: np.ndarray, k: int = 100) -> float:
    valid = ~np.isnan(pred) & ~np.isnan(true)
    pv, tv = pred[valid], true[valid]
    if len(pv) < k:
        return 0.0
    idx = np.argsort(np.abs(tv))[::-1][:k]
    return float(np.mean(np.sign(pv[idx]) == np.sign(tv[idx])))


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    decoder, mean_deltas = load_vcc_decoder()
    vcc_ctrl = load_vcc_controls()
    kg = load_kg_sentences()

    cg_genes = [g.upper() for g in vcc_ctrl["genes"]]
    cg_idx_map = {g: i for i, g in enumerate(cg_genes)}
    h1_ctrl = np.asarray(vcc_ctrl["expression"], dtype=np.float32)
    mean_vec = np.array([mean_deltas[g] for g in cg_genes], dtype=np.float32)
    baseline = np.maximum(0.0, h1_ctrl + mean_vec)

    common_genes = [
        g.strip() for g in (OUTPUT_DIR / "common_hgnc_genes.txt").read_text(encoding="utf-8").splitlines() if g.strip()
    ]
    common_cg_idx = np.array([cg_idx_map[g] for g in common_genes if g in cg_idx_map])

    pb = np.load(OUTPUT_DIR / "developmental_pseudobulks.npz", allow_pickle=False)
    pb_X = pb["X"]  # (31, 18080)
    div_df = pd.read_csv(OUTPUT_DIR / "lineage_vs_h1_divergence.csv")
    lineage_ids = div_df["lineage_id"].astype(str).tolist()

    # 1. Cross-assay normalization check: re-normalize within 10,956 common genes only
    pb_common_lin = np.expm1(pb_X[:, common_cg_idx].astype(np.float64))
    row_sums = np.maximum(pb_common_lin.sum(axis=1, keepdims=True), 1e-12)
    pb_common_norm = np.log1p(pb_common_lin * (10000.0 / row_sums)).astype(np.float32)

    h1_c = pb_common_norm[0]
    h1_top1k_c = set(np.argsort(h1_c)[::-1][:1000].tolist())
    renorm_rows = []
    for i, lid in enumerate(lineage_ids):
        v = pb_common_norm[i]
        v_top1k = set(np.argsort(v)[::-1][:1000].tolist())
        jacc_c = len(h1_top1k_c & v_top1k) / max(1, len(h1_top1k_c | v_top1k))
        renorm_rows.append(
            {
                "lineage_id": lid,
                "raw_pearson_vs_H1": float(div_df.loc[i, "pearson_vs_H1"]),
                "common10k_pearson_vs_H1": round(safe_pearson(v, h1_c), 4),
                "raw_top1k_jaccard": float(div_df.loc[i, "top1k_jaccard_vs_H1"]),
                "common10k_top1k_jaccard": round(jacc_c, 4),
            }
        )
    renorm_df = pd.DataFrame(renorm_rows)
    renorm_df.to_csv(OUTPUT_DIR / "cross_assay_renorm_comparison.csv", index=False)

    # 2. End-to-End Non-Oracle STRING-KG Predictor + Decoder on ARC_H1 -> ARC_H1_VAL (44 unseen perturbations)
    meta = json.loads((PIE_VCC_DIR / "preprocessed" / "meta.json").read_text(encoding="utf-8"))
    pie_genes = [g.upper() for g in meta["genes"]]
    pie_gene_to_idx = {g: i for i, g in enumerate(pie_genes)}
    shared_genes = [g for g in cg_genes if g in pie_gene_to_idx]
    shared_cg_idx = np.array([cg_genes.index(g) for g in shared_genes])
    shared_pie_idx = np.array([pie_gene_to_idx[g] for g in shared_genes])

    delta_p = np.load(PIE_VCC_DIR / "preprocessed" / "delta_p.npy")
    fdr = np.load(PIE_VCC_DIR / "preprocessed" / "fdr.npy")
    tested = np.load(PIE_VCC_DIR / "preprocessed" / "tested.npy")
    ctx_ids = np.load(PIE_VCC_DIR / "preprocessed" / "ctx_ids.npy")
    pert_ids = np.load(PIE_VCC_DIR / "preprocessed" / "pert_ids.npy")
    id_to_pert = {v: k for k, v in meta["pert_to_id"].items()}
    id_to_ctx = {v: k for k, v in meta["context_to_id"].items()}

    # Build STRING v2023 TF-IDF + SVD embeddings over all 19,881 KG genes
    kg_genes = list(kg.keys())
    kg_texts = [kg[g].replace("\n", " ") for g in kg_genes]
    tfidf = TfidfVectorizer(max_features=2048, token_pattern=r"[A-Za-z0-9\-]+")
    kg_mat = tfidf.fit_transform(kg_texts)
    svd = TruncatedSVD(n_components=48, random_state=42)
    kg_emb_all = svd.fit_transform(kg_mat)
    kg_emb_map = {g.upper(): kg_emb_all[i] for i, g in enumerate(kg_genes)}

    def featurize_pert(pert_symbol: str) -> np.ndarray:
        emb = kg_emb_map.get(pert_symbol.upper(), np.zeros(48, dtype=np.float32))
        b_expr = float(h1_ctrl[cg_idx_map[pert_symbol.upper()]]) if pert_symbol.upper() in cg_idx_map else 0.0
        return np.concatenate([emb, [b_expr]]).astype(np.float32)

    train_rows = [i for i in range(meta["num_rows"]) if id_to_ctx[int(ctx_ids[i])] == "ARC_H1"]
    val_rows = [i for i in range(meta["num_rows"]) if id_to_ctx[int(ctx_ids[i])] == "ARC_H1_VAL"]

    cg_mean_shared = mean_vec[shared_cg_idx]
    X_kg_tr = np.vstack([featurize_pert(id_to_pert[int(pert_ids[i])]) for i in train_rows])
    Y_res_tr = np.nan_to_num(delta_p[train_rows][:, shared_pie_idx] - cg_mean_shared[None, :], nan=0.0)

    # Ridge predicts residual shift solely from STRING KG + target baseline expression (NO oracle test labels!)
    kg_ridge = Ridge(alpha=25.0)
    kg_ridge.fit(X_kg_tr, Y_res_tr)

    # Retrain custom H1-calibrated MLP decoder on ARC_H1 (oracle train ranks -> true train residuals)
    task_oh = [0.0] * 7 + [1.0]
    X_dec_tr, y_dec_tr = [], []
    for row_i in train_rows:
        res = np.nan_to_num(delta_p[row_i, shared_pie_idx] - cg_mean_shared, nan=0.0)
        up_idx = [j for j in np.argsort(res)[::-1][:100] if res[j] > 0.05]
        dn_idx = [j for j in np.argsort(res)[:100] if res[j] < -0.05]
        for is_up, g_list in ((1.0, up_idx), (0.0, dn_idx)):
            for rank, j in enumerate(g_list):
                cg_i = shared_cg_idx[j]
                X_dec_tr.append([is_up, float(rank), float(len(up_idx)), float(len(dn_idx))] + task_oh + [float(baseline[cg_i])])
                y_dec_tr.append(float(res[j]))
    cal_mlp = MLPRegressor(hidden_layer_sizes=(32, 32, 32), max_iter=80, random_state=42)
    cal_mlp.fit(np.asarray(X_dec_tr, dtype=np.float32), np.asarray(y_dec_tr, dtype=np.float32))

    # Evaluate on the 44 held-out ARC_H1_VAL perturbations
    e2e_rows = []
    for row_i in val_rows:
        pert = id_to_pert[int(pert_ids[row_i])]
        true_dp = delta_p[row_i, shared_pie_idx]
        pred_res = kg_ridge.predict(featurize_pert(pert).reshape(1, -1))[0]
        pred_delta_raw = cg_mean_shared + pred_res

        # Non-oracle ranked gene lists emitted by the STRING-KG Stage 1 surrogate
        up_idx = np.argsort(pred_res)[::-1][:100].tolist()
        dn_idx = np.argsort(pred_res)[:100].tolist()
        up_genes = [shared_genes[j] for j in up_idx]
        dn_genes = [shared_genes[j] for j in dn_idx]

        # Decode non-oracle ranks through (a) pretrained CellGemma VCC decoder & (b) calibrated MLP decoder
        _, cg_nonoracle_lfc = reconstruct_from_ranked_genes(up_genes, dn_genes, cg_genes, h1_ctrl, baseline, decoder)
        cg_nonoracle_s = cg_nonoracle_lfc[shared_cg_idx]

        cal_res = np.zeros_like(baseline, dtype=np.float32)
        feats_v, idxs_v = [], []
        for is_up, g_list in ((1.0, up_idx), (0.0, dn_idx)):
            for rank, j in enumerate(g_list):
                cg_i = shared_cg_idx[j]
                feats_v.append([is_up, float(rank), 100.0, 100.0] + task_oh + [float(baseline[cg_i])])
                idxs_v.append(cg_i)
        cal_res[idxs_v] = cal_mlp.predict(np.asarray(feats_v, dtype=np.float32))
        cal_nonoracle_s = (baseline + cal_res - h1_ctrl)[shared_cg_idx]

        e2e_rows.append(
            {
                "perturbation": pert,
                "n_fdr05_degs": int((tested[row_i] & (fdr[row_i] < 0.05)).sum()),
                "mean_shift_pearson": round(safe_pearson(cg_mean_shared, true_dp), 4),
                "string_ridge_pearson": round(safe_pearson(pred_delta_raw, true_dp), 4),
                "string_plus_cg_vcc_dec_pearson": round(safe_pearson(cg_nonoracle_s, true_dp), 4),
                "string_plus_cal_mlp_pearson": round(safe_pearson(cal_nonoracle_s, true_dp), 4),
                "mean_shift_overlap50": round(overlap_at_k(cg_mean_shared, true_dp, 50), 4),
                "string_ridge_overlap50": round(overlap_at_k(pred_delta_raw, true_dp, 50), 4),
                "string_plus_cal_mlp_overlap50": round(overlap_at_k(cal_nonoracle_s, true_dp, 50), 4),
                "string_ridge_dir100": round(direction_accuracy(pred_delta_raw, true_dp, 100), 4),
                "string_plus_cal_mlp_dir100": round(direction_accuracy(cal_nonoracle_s, true_dp, 100), 4),
            }
        )
    e2e_df = pd.DataFrame(e2e_rows).sort_values("n_fdr05_degs", ascending=False)
    e2e_df.to_csv(OUTPUT_DIR / "non_oracle_e2e_benchmark_val44.csv", index=False)

    # 3. 2D Developmental PCA Manifold + Perturbation Projection
    pca = PCA(n_components=2, random_state=42)
    coords_lin = pca.fit_transform(pb_common_norm)
    manifold_rows = [
        {
            "node": lineage_ids[i],
            "kind": "hESC_Control" if i == 0 else "Developmental_Lineage",
            "pc1": round(float(coords_lin[i, 0]), 4),
            "pc2": round(float(coords_lin[i, 1]), 4),
            "source_file": str(div_df.loc[i, "source_file"]),
        }
        for i in range(len(lineage_ids))
    ]
    # Project perturbed H1 endpoints onto the exact same 2D developmental PCA space
    pie_common_idx = np.array([pie_gene_to_idx[g] for g in common_genes if g in pie_gene_to_idx])
    common_in_shared = [i for i, g in enumerate(common_genes) if g in pie_gene_to_idx]
    traj_perts = ["DOT1L", "PRDM14", "KDM1A", "SMARCA4", "PAXIP1", "SMARCB1", "EHMT1", "SOX2", "SALL4", "CALM3", "SH3BP4"]
    pert_lookup = {(id_to_pert[int(pert_ids[r])], id_to_ctx[int(ctx_ids[r])]): r for r in range(meta["num_rows"])}
    for p_name in traj_perts:
        r_idx = pert_lookup.get((p_name, "ARC_H1_VAL")) or pert_lookup.get((p_name, "ARC_H1"))
        if r_idx is None:
            continue
        p_vec = h1_c.copy()
        p_vec[common_in_shared] = np.maximum(0.0, h1_c[common_in_shared] + np.nan_to_num(delta_p[r_idx, pie_common_idx], nan=0.0))
        pc = pca.transform(p_vec.reshape(1, -1))[0]
        manifold_rows.append(
            {
                "node": f"H1+{p_name}_KD",
                "kind": "Perturbed_H1_Endpoint",
                "pc1": round(float(pc[0]), 4),
                "pc2": round(float(pc[1]), 4),
                "source_file": id_to_ctx[int(ctx_ids[r_idx])],
            }
        )
    manifold_df = pd.DataFrame(manifold_rows)
    manifold_df.to_csv(OUTPUT_DIR / "developmental_manifold_pca2d.csv", index=False)

    # 4. Curated Developmental Gene-Program Shifts (Observed H1 perturbations + Lineages)
    prog_rows = []
    for p_name in traj_perts:
        r_idx = pert_lookup.get((p_name, "ARC_H1_VAL")) or pert_lookup.get((p_name, "ARC_H1"))
        if r_idx is None:
            continue
        row_d: dict[str, object] = {"perturbation": p_name, "context": id_to_ctx[int(ctx_ids[r_idx])]}
        for prog_name, g_list in DEV_GENE_PROGRAMS.items():
            vals = [float(delta_p[r_idx, pie_gene_to_idx[g]]) for g in g_list if g in pie_gene_to_idx and not np.isnan(delta_p[r_idx, pie_gene_to_idx[g]])]
            row_d[prog_name] = round(float(np.mean(vals)) if vals else 0.0, 4)
        prog_rows.append(row_d)
    prog_df = pd.DataFrame(prog_rows)
    prog_df.to_csv(OUTPUT_DIR / "developmental_program_shifts.csv", index=False)

    print("=== CROSS-ASSAY COMMON-10,956 RENORM VS RAW (SELECTED) ===")
    print(renorm_df[renorm_df["lineage_id"].str.contains("H1|NeuralCrest|Kidney_Podocyte|Cao_Fetal_Heart|Cao_Fetal_Telencephalon|Male_GermCell|Female_GermCell")].to_string(index=False))
    print("\n=== NON-ORACLE END-TO-END MODEL BENCHMARK ON 44 UNSEEN ARC_H1_VAL PERTURBATIONS ===")
    for col in (
        "mean_shift_pearson",
        "string_ridge_pearson",
        "string_plus_cg_vcc_dec_pearson",
        "string_plus_cal_mlp_pearson",
        "mean_shift_overlap50",
        "string_ridge_overlap50",
        "string_plus_cal_mlp_overlap50",
        "string_ridge_dir100",
        "string_plus_cal_mlp_dir100",
    ):
        print(f"{col}: mean={e2e_df[col].mean():.4f} | median={e2e_df[col].median():.4f}")
    print("\n=== CURATED DEVELOPMENTAL GENE-PROGRAM MEAN DELTA_P BY H1 CRISPRi KNOCKDOWN ===")
    print(prog_df.to_string(index=False))
    print(f"\nPCA explained variance ratio (PC1, PC2): {pca.explained_variance_ratio_.round(4).tolist()}")


if __name__ == "__main__":
    main()
