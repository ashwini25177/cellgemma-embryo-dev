"""Shared CellGemma + developmental single-cell helper utilities for Project 1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file as load_safetensors_np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CELLGEMMA_DIR = DATA_DIR / "cellgemma_vcc"
PIE_VCC_DIR = DATA_DIR / "pie_arc_vcc_25"
ATLAS_DIR = DATA_DIR / "developmental_atlases"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


class ExpressionDecoderNumPy:
    """Pure-NumPy inference implementation of CellGemma's Stage 2 ExpressionDecoder MLP."""

    def __init__(self, state_dict: dict[str, np.ndarray], hidden_count: int = 3, max_exp_arg: float = 88.0):
        self.w = state_dict
        self.hidden_count = hidden_count
        self.max_exp_arg = max_exp_arg

    def __call__(self, features: np.ndarray, control_expression: np.ndarray) -> np.ndarray:
        eps = 1e-6
        ctrl = control_expression.astype(np.float32).reshape(-1, 1)
        x = np.concatenate([features.astype(np.float32), ctrl], axis=1)

        # BatchNorm1d (mlp.0 / bn0) in eval mode (PyTorch default bn_eps = 1e-5)
        mean = self.w["mlp.0.running_mean"]
        var = self.w["mlp.0.running_var"]
        gamma = self.w["mlp.0.weight"]
        beta = self.w["mlp.0.bias"]
        x = (x - mean) / np.sqrt(var + 1e-5) * gamma + beta

        # Sequential Linear + ReLU hidden layers (mlp.1, mlp.3, mlp.5)
        for layer_idx in (1, 3, 5):
            x = x @ self.w[f"mlp.{layer_idx}.weight"].T + self.w[f"mlp.{layer_idx}.bias"]
            x = np.maximum(x, 0.0)

        # Final linear projection (mlp.7)
        x = x @ self.w["mlp.7.weight"].T + self.w["mlp.7.bias"]

        # Bounded non-negative exponential activation for negative deltas
        ctrl_safe = ctrl - np.where(x >= 0.0, eps, -eps)
        exp_term = np.minimum(x / ctrl_safe, self.max_exp_arg)
        neg_delta = ctrl_safe * (np.exp(exp_term) - 1.0)
        return np.where(x > 0.0, x, neg_delta) + eps


def load_vcc_decoder(base_dir: Path = CELLGEMMA_DIR) -> tuple[ExpressionDecoderNumPy, dict[str, float]]:
    """Load the pretrained CellGemma VCC ExpressionDecoder and global mean-delta map."""
    vcc_dir = base_dir / "decoders" / "vcc"
    cfg = json.loads((vcc_dir / "config.json").read_text(encoding="utf-8"))
    weights = load_safetensors_np(str(vcc_dir / "model.safetensors"))
    decoder = ExpressionDecoderNumPy(weights, hidden_count=len(cfg["hidden_dims"]))
    mean_deltas = json.loads((vcc_dir / "mean_delta_global.json").read_text(encoding="utf-8"))
    mean_deltas_upper = {k.upper(): float(v) for k, v in mean_deltas.items()}
    return decoder, mean_deltas_upper


def load_vcc_controls(base_dir: Path = CELLGEMMA_DIR, pie_dir: Path = PIE_VCC_DIR) -> dict[str, Any]:
    """Build the H1 hESC control vector aligned to CellGemma's VCC decoder gene space."""
    mean_deltas = json.loads((base_dir / "decoders" / "vcc" / "mean_delta_global.json").read_text(encoding="utf-8"))
    cg_genes = [k.upper() for k in mean_deltas.keys()]

    meta = json.loads((pie_dir / "preprocessed" / "meta.json").read_text(encoding="utf-8"))
    pie_genes = [g.upper() for g in meta["genes"]]
    pie_idx = {g: i for i, g in enumerate(pie_genes)}
    ctrl_means = np.load(pie_dir / "preprocessed" / "ctrl_means.npy")  # (2, G): ARC_H1, ARC_H1_VAL
    arc_h1_ctrl = ctrl_means[meta["context_to_id"]["ARC_H1"]]

    aligned_ctrl = np.zeros(len(cg_genes), dtype=np.float32)
    for i, g in enumerate(cg_genes):
        if g in pie_idx:
            aligned_ctrl[i] = float(arc_h1_ctrl[pie_idx[g]])

    return {
        "cell_line": "H1-hESC",
        "cell_line_id": "CVCL_9771",
        "genes": cg_genes,
        "expression": aligned_ctrl,
    }


def load_kg_sentences(base_dir: Path = CELLGEMMA_DIR) -> dict[str, str]:
    """Load CellGemma's STRING v2023 gene knowledge-graph sentences."""
    return json.loads((base_dir / "kg_sentences.json").read_text(encoding="utf-8"))


def top_genes(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
    """Format top-k expressed genes (>0), descending, as a CellGemma sentence."""
    idx = np.argsort(v)[::-1]
    ranked = [genes[i] for i in idx if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(
    perturbation_text: str,
    genes: list[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    k: int = 1000,
) -> str:
    """Build a Stage 1 CellGemma prompt matching the official chat template body."""
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes, k=k)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes, k=k)}\n"
        "Target: "
    )


def reconstruct_from_ranked_genes(
    up_genes: list[str],
    down_genes: list[str],
    genes: list[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoderNumPy,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct continuous post-perturbation expression and LFC via ExpressionDecoder."""
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up = [g.upper() for g in up_genes if g.upper() in gene_to_idx]
    down = [g.upper() for g in down_genes if g.upper() in gene_to_idx]
    residual_vec = np.zeros_like(baseline, dtype=np.float32)

    if up or down:
        task_oh = [0.0] * 7 + [1.0]  # mean_global residual task
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(float(baseline[idx]))
                idxs.append(idx)
        deltas = decoder(
            np.asarray(feats, dtype=np.float32),
            np.asarray(ctrl_vals, dtype=np.float32),
        )
        residual_vec[idxs] = deltas.flatten()

    predicted_expr = baseline + residual_vec
    return predicted_expr, predicted_expr - ctrl_expr
