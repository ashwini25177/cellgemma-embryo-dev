"""Step 3: Analyze how H1 hESC CRISPRi perturbations (PIE_arc_vcc_25) shift cells toward or away
from 30 human embryonic and fetal organ lineages, and benchmark CellGemma's Stage 2 ExpressionDecoder
vs. Mean Shift on the 44 held-out ARC_H1_VAL perturbations.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

from cellgemma_utils import (
    OUTPUT_DIR,
    PIE_VCC_DIR,
    load_vcc_controls,
    load_vcc_decoder,
    reconstruct_from_ranked_genes,
)


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    mask = ~np.isnan(a) & ~np.isnan(b)
    if mask.sum() < 3:
        return 0.0
    av, bv = a[mask], b[mask]
    if np.std(av) == 0.0 or np.std(bv) == 0.0:
        return 0.0
    return float(np.corrcoef(av, bv)[0, 1])


def safe_cosine(a: np.ndarray, b: np.ndarray) -> float:
    mask = ~np.isnan(a) & ~np.isnan(b)
    if mask.sum() < 3:
        return 0.0
    av, bv = a[mask], b[mask]
    na, nb = float(np.linalg.norm(av)), float(np.linalg.norm(bv))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(av, bv) / (na * nb))


def overlap_at_k(pred: np.ndarray, true: np.ndarray, k: int = 50) -> float:
    valid = ~np.isnan(pred) & ~np.isnan(true)
    pv, tv = pred[valid], true[valid]
    if len(pv) < k:
        return 0.0
    p_top = set(np.argsort(np.abs(pv))[::-1][:k].tolist())
    t_top = set(np.argsort(np.abs(tv))[::-1][:k].tolist())
    return float(len(p_top & t_top) / k)


def direction_accuracy(pred: np.ndarray, true: np.ndarray, top_k: int = 100) -> float:
    valid = ~np.isnan(pred) & ~np.isnan(true)
    pv, tv = pred[valid], true[valid]
    if len(pv) < top_k:
        return 0.0
    idx = np.argsort(np.abs(tv))[::-1][:top_k]
    return float(np.mean(np.sign(pv[idx]) == np.sign(tv[idx])))


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    decoder, mean_deltas = load_vcc_decoder()
    vcc_ctrl = load_vcc_controls()
    cg_genes = [g.upper() for g in vcc_ctrl["genes"]]
    h1_ctrl = np.asarray(vcc_ctrl["expression"], dtype=np.float32)
    mean_vec = np.array([mean_deltas[g] for g in cg_genes], dtype=np.float32)
    baseline = np.maximum(0.0, h1_ctrl + mean_vec)

    # Load PIE_arc_vcc_25 matrices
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

    # Load developmental lineage pseudobulks aligned to cg_genes
    pb = np.load(OUTPUT_DIR / "developmental_pseudobulks.npz", allow_pickle=False)
    pb_X = pb["X"]  # (31, 18080) row 0 is H1_hESC_Control
    lineage_ids = pd.read_csv(OUTPUT_DIR / "lineage_vs_h1_divergence.csv")["lineage_id"].astype(str).tolist()
    h1_shared = pb_X[0, shared_cg_idx]
    cg_mean_shared = mean_vec[shared_cg_idx]

    # 1. Perturbation-to-Lineage Fate Shift Matrix:
    #    For each developmental lineage L (rows 1..30), compute developmental shift vector
    #    D_L = (L_expr - H1_expr) on shared genes, then correlate every CRISPRi delta_p with D_L!
    #    Positive Pearson => knockdown pushes H1 hESC transcriptome TOWARD that embryonic/fetal lineage.
    lineage_diffs = {}
    for l_i in range(1, len(lineage_ids)):
        lineage_diffs[lineage_ids[l_i]] = pb_X[l_i, shared_cg_idx] - h1_shared

    fate_rows = []
    top_driver_rows = []
    for row_i in range(meta["num_rows"]):
        pert = id_to_pert[int(pert_ids[row_i])]
        ctx = id_to_ctx[int(ctx_ids[row_i])]
        dp_shared = delta_p[row_i, shared_pie_idx]
        n_sig = int((tested[row_i] & (fdr[row_i] < 0.05)).sum())
        row_dict: dict[str, object] = {"perturbation": pert, "context": ctx, "n_fdr05_degs": n_sig}
        for lid, diff_vec in lineage_diffs.items():
            row_dict[lid] = round(safe_pearson(dp_shared, diff_vec), 4)
        fate_rows.append(row_dict)

    fate_df = pd.DataFrame(fate_rows)
    fate_df.to_csv(OUTPUT_DIR / "perturbation_to_lineage_fate_matrix.csv", index=False)

    # Summarize top activating & repressing perturbations for each developmental lineage
    for lid in lineage_diffs:
        sub = fate_df.sort_values(lid, ascending=False)
        top_pos = sub.head(3)
        top_neg = sub.tail(3).iloc[::-1]
        top_driver_rows.append(
            {
                "lineage_id": lid,
                "top_activating_kds": "; ".join(
                    f"{r.perturbation} ({getattr(r, lid):+.3f}, {r.context})" for r in top_pos.itertuples()
                ),
                "top_repressing_kds": "; ".join(
                    f"{r.perturbation} ({getattr(r, lid):+.3f}, {r.context})" for r in top_neg.itertuples()
                ),
            }
        )
    drivers_df = pd.DataFrame(top_driver_rows)
    drivers_df.to_csv(OUTPUT_DIR / "top_fate_driving_perturbations.csv", index=False)

    # 2. Benchmark Stage 2 Decoders on held-out ARC_H1_VAL (44 perturbations) vs ARC_H1 train (146 perturbations)
    #    Compare: (a) Mean Shift baseline, (b) CellGemma pretrained ExpressionDecoder (oracle residual signs),
    #             (c) Custom H1-calibrated MLP Decoder retrained on ARC_H1 training residual rankings (146 perts)
    train_idx = [i for i in range(meta["num_rows"]) if id_to_ctx[int(ctx_ids[i])] == "ARC_H1"]
    val_idx = [i for i in range(meta["num_rows"]) if id_to_ctx[int(ctx_ids[i])] == "ARC_H1_VAL"]

    # Build training pairs (13 features -> residual delta) from ARC_H1 top-100 up / top-100 down residual genes
    task_oh = [0.0] * 7 + [1.0]
    X_tr, y_tr = [], []
    for row_i in train_idx:
        dp_s = delta_p[row_i, shared_pie_idx]
        res = dp_s - cg_mean_shared
        up_order = [j for j in np.argsort(res)[::-1][:100] if res[j] > 0.05]
        dn_order = [j for j in np.argsort(res)[:100] if res[j] < -0.05]
        n_up, n_dn = float(len(up_order)), float(len(dn_order))
        for is_up, g_list in ((1.0, up_order), (0.0, dn_order)):
            for rank, j in enumerate(g_list):
                cg_i = shared_cg_idx[j]
                X_tr.append([is_up, float(rank), n_up, n_dn] + task_oh + [float(baseline[cg_i])])
                y_tr.append(float(res[j]))

    custom_mlp = MLPRegressor(hidden_layer_sizes=(32, 32, 32), max_iter=80, random_state=42)
    custom_mlp.fit(np.asarray(X_tr, dtype=np.float32), np.asarray(y_tr, dtype=np.float32))

    eval_rows = []
    for row_i in val_idx:
        pert = id_to_pert[int(pert_ids[row_i])]
        dp_s = delta_p[row_i, shared_pie_idx]
        res = dp_s - cg_mean_shared
        up_idx = [j for j in np.argsort(res)[::-1][:100] if res[j] > 0.05]
        dn_idx = [j for j in np.argsort(res)[:100] if res[j] < -0.05]
        up_genes = [shared_genes[j] for j in up_idx]
        dn_genes = [shared_genes[j] for j in dn_idx]

        # Pretrained CellGemma ExpressionDecoder (oracle signs)
        _, cg_pred_lfc = reconstruct_from_ranked_genes(up_genes, dn_genes, cg_genes, h1_ctrl, baseline, decoder)
        cg_pred_s = cg_pred_lfc[shared_cg_idx]

        # Custom H1-calibrated MLP Decoder
        custom_res = np.zeros_like(baseline, dtype=np.float32)
        feats_v, idxs_v = [], []
        n_up, n_dn = float(len(up_idx)), float(len(dn_idx))
        for is_up, g_list in ((1.0, up_idx), (0.0, dn_idx)):
            for rank, j in enumerate(g_list):
                cg_i = shared_cg_idx[j]
                feats_v.append([is_up, float(rank), n_up, n_dn] + task_oh + [float(baseline[cg_i])])
                idxs_v.append(cg_i)
        if feats_v:
            custom_res[idxs_v] = custom_mlp.predict(np.asarray(feats_v, dtype=np.float32))
        custom_pred_s = (baseline + custom_res - h1_ctrl)[shared_cg_idx]

        eval_rows.append(
            {
                "perturbation": pert,
                "n_fdr05_degs": int((tested[row_i] & (fdr[row_i] < 0.05)).sum()),
                "mean_shift_pearson": round(safe_pearson(cg_mean_shared, dp_s), 4),
                "cellgemma_dec_oracle_pearson": round(safe_pearson(cg_pred_s, dp_s), 4),
                "custom_mlp_oracle_pearson": round(safe_pearson(custom_pred_s, dp_s), 4),
                "mean_shift_overlap50": round(overlap_at_k(cg_mean_shared, dp_s, 50), 4),
                "cellgemma_dec_overlap50": round(overlap_at_k(cg_pred_s, dp_s, 50), 4),
                "custom_mlp_overlap50": round(overlap_at_k(custom_pred_s, dp_s, 50), 4),
                "cellgemma_dec_dir100": round(direction_accuracy(cg_pred_s, dp_s, 100), 4),
                "custom_mlp_dir100": round(direction_accuracy(custom_pred_s, dp_s, 100), 4),
            }
        )

    eval_df = pd.DataFrame(eval_rows).sort_values("n_fdr05_degs", ascending=False)
    eval_df.to_csv(OUTPUT_DIR / "vcc_decoder_benchmark_val44.csv", index=False)

    print("=== TOP LINEAGE FATE-DRIVING H1 CRISPRi KNOCKDOWNS (SAMPLE) ===")
    print(drivers_df.head(14).to_string(index=False))
    print("\n=== ARC_H1_VAL (44 UNSEEN PERTURBATIONS) STAGE-2 DECODER SUMMARY ===")
    for col in (
        "mean_shift_pearson",
        "cellgemma_dec_oracle_pearson",
        "custom_mlp_oracle_pearson",
        "mean_shift_overlap50",
        "cellgemma_dec_overlap50",
        "custom_mlp_overlap50",
        "cellgemma_dec_dir100",
        "custom_mlp_dir100",
    ):
        print(f"{col}: mean={eval_df[col].mean():.4f} | median={eval_df[col].median():.4f}")


if __name__ == "__main__":
    main()
