# Project 1: In Silico Perturbation Modeling of Human Embryonic & Organ Developmental Trajectories Beyond H1 hESCs

## 1. Scientific Goal & Why This Project Matters
In Google DeepMind’s **CellGemma** (`google/cellgemma-e4b`), there is a sharp divide between **Stage 1 pre-training** and **Stage 2 perturbation fine-tuning**:
- **Stage 1** includes **717 CZ CELLxGENE & Human Cell Atlas (HCA)** single-cell datasets spanning primary human tissues and **developmental stages**.
- **Stage 2** perturbation data is heavily concentrated in **immortalized cancer cell lines and adult PBMCs**. The **only** embryonic/developmental perturbation dataset in Stage 2 is the **Virtual Cell Challenge 2025 (VCC)** in **H1 human embryonic stem cells (hESCs)**, where CellGemma’s Pearson $\Delta$ is **`0.16 ± 0.02`** (vs. `0.11 ± 0.01` Mean Shift), compared to `0.56–0.76` on Tahoe-100M cancer drug screens.

**Project Objective:**  
Bridge **H1 hESC CRISPRi perturbations** (`PIE_arc_vcc_25` + `decoders/vcc/`) with **primary human embryonic and fetal organ scRNA-seq atlases** (CZ CELLxGENE) to:
1. Map how H1 hESC gene knockdowns alter early **lineage-commitment and developmental marker programs** (e.g., neural crest, meninges, renal/kidney, lung, limb, gonadal lineages).
2. Test **zero-shot transfer** of CellGemma + `decoders/vcc/` from pluripotent H1 hESCs onto early embryonic/fetal organ progenitor states.
3. Build and benchmark a **developmental-stage-conditioned `ExpressionDecoder` / fine-tuning recipe** (plus STRING v2023 PPI priors from `kg_sentences.json`) that generalizes across embryonic tissues.

---

## 2. Downloaded Local Data Inventory (`~8.0 GB` Total Verified)

All core metadata, pretrained CellGemma VCC decoder assets, preprocessed H1 hESC CRISPRi perturbation matrices, and 8 curated human embryonic & fetal organ `.h5ad` atlases have been downloaded to this workspace:

### A. CellGemma Stage 1/2 Tokenizer, Knowledge Graph & VCC Decoder (`data/cellgemma_vcc/`)
Source: [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) (Apache 2.0)
- `tokenizer.json` (`39.7 MB`) & `tokenizer_config.json`: Extended **282,025-token** vocabulary including **19,881 canonical HGNC human protein-coding gene tokens**.
- `kg_sentences.json` (`30.1 MB`): Precomputed **STRING v2023** functional interaction network sentences for CRISPR knockdown & cytokine conditioning.
- `controls_sample.json` (`65.2 MB`): Sample control expression profiles across CellGemma datasets (including `vcc` H1 hESCs).
- `decoders/vcc/`:
  - `config.json`: Decoder MLP config (`input_dim: 12`, `hidden_dims: [32, 32, 32]`).
  - `mean_delta_global.json` (`603 KB`): Dataset-wide mean perturbation shift vector for residual baseline $x_{\text{ctrl}} + \bar{\Delta}_{\text{global}}$.
  - `model.safetensors` (`11.8 KB`): Pretrained Stage 2 `ExpressionDecoder` weights for VCC.

### B. Virtual Cell Challenge 2025 — Preprocessed H1 hESC CRISPRi Perturb-seq (`data/pie_arc_vcc_25/`)
Source: [`arcinstitute/PIE_arc_vcc_25`](https://huggingface.co/datasets/arcinstitute/PIE_arc_vcc_25) (Arc Institute; Roohani et al., 2025)
- `de/competition_train.parquet` (`58.8 MB`): **208,067 cells** (`38,176` non-targeting controls, **146 perturbed genes**, `1,566,978` DE rows in `ARC_H1` / Cellosaurus `CVCL_9771`).
- `de/competition_val.parquet` (`17.7 MB`): **88,961 cells** (`38,176` controls, **44 perturbed genes**, `472,187` DE rows in `ARC_H1_VAL`).
- `preprocessed/`: Full aligned NumPy arrays over **N = 190** perturbation pairs and **G = 12,286** genes (`ctrl_means.npy`, `delta_p.npy`, `lfc_true.npy`, `fold_changes.npy`, `fdr.npy`, `tested.npy`, `ctx_ids.npy`, `pert_ids.npy`, `meta.json`, `contexts.yaml`).
- `data/vcc_metadata/` (`gene_names.csv` [18,080 genes], `pert_counts_Validation.csv` [50 validation knockdown targets + median UMIs]).

### C. Human Embryonic & Fetal Organ Developmental Atlases (`data/developmental_atlases/`)
Source: [CZ CELLxGENE Discover](https://cellxgene.cziscience.com/) (all verified valid HDF5 `.h5ad` files, **`~7.80 GB`** total)
1. `cao_human_fetal_1M_subset.h5ad` (`4.60 GB`, **1,001,288 cells**) — Cao et al. *Science* 2020 human fetal gene expression atlas across **15 fetal organs** (`10.1126/science.aba7721`).
2. `human_embryonic_limb_125955cells.h5ad` (`1.48 GB`, **125,955 cells**) — Human embryonic limb cell atlas resolved in space and time (`10.1038/s41586-023-06806-x`).
3. `human_fetal_lung_all_71752cells.h5ad` (`897.2 MB`, **71,752 cells**) — Human fetal lung proximal-distal differentiation atlas (`10.1016/j.cell.2022.11.005`).
4. `human_embryonic_male_gonad_31749cells.h5ad` (`362.0 MB`, **31,749 cells**) — Human embryonic male gonadal tissue (`10.1016/j.devcel.2024.01.006`).
5. `human_embryonic_female_gonad_21049cells.h5ad` (`273.1 MB`, **21,049 cells**) — Human embryonic female gonadal tissue (`10.1016/j.devcel.2024.01.006`).
6. `human_fetal_kidney_12275cells.h5ad` (`116.7 MB`, **12,275 cells**) — Human fetal kidney development (`10.1371/journal.pbio.3000152`).
7. `human_embryonic_meninges_neural_5_13pcw_9286cells.h5ad` (`71.2 MB`, **9,286 cells**) — Human embryonic meninges neural cells, 5–13 post-conceptional weeks (`10.1101/2025.07.08.663122`).
8. `human_embryonic_meninges_neural_crest_5_13pcw_6465cells.h5ad` (`45.7 MB`, **6,465 cells**) — Human embryonic neural crest, 5–13 pcw (`10.1101/2025.07.08.663122`).

### D. Reference Notebook (`notebooks/`)
- `cellgemma-inference.ipynb` (`22 KB`) — Official [`google-gemma/docs`](https://github.com/google-gemma/docs/blob/main/docs/notebooks/cellgemma-inference.ipynb) Stage 1 + Stage 2 inference workflow.

---

## 3. Remaining Multi-GB Optional Files (Disk Space Guarded)

Your `C:` drive has **`~33 GB` free** after downloading the 8 fetal/embryonic organ atlases above. Run `scripts/download_optional_large_datasets.ps1` only if you want either of these ~15.5 GB files locally (or stream them directly in **Google Colab / Cloud GPU**):

| Optional Dataset / Weights | Size | Command Flag |
| :--- | :---: | :--- |
| **CellGemma Full Model Weights (`google/cellgemma-e4b` BF16 3 shards)** | `15.46 GB` | `-IncludeModelWeights` |
| **Raw VCC Single-Cell `adata_Training.h5ad` (`~208k–300k` cells)** | `15.48 GB` | `-IncludeRawVCC` |

---

## 4. End-to-End Research Workflow (How Everything Fits Together)

1. **Environment Setup (Local or Colab):**
   - Local Windows currently does not have `python` or `wsl` installed. Install Python 3.11+ (or Miniforge/uv) and packages:
     ```bash
     pip install -U torch transformers accelerate safetensors huggingface_hub scanpy anndata pyarrow scipy scikit-learn
     ```
   - *(GPU note: full BF16 CellGemma inference needs ~16 GB+ VRAM or 4-bit quantization / Google Colab A100/L4 GPU; Stage 2 & `PIE_arc_vcc_25` matrix analysis runs on CPU.)*
2. **Harmonize Gene Space & Preprocessing (Exact CellGemma Protocol):**
   - Map all developmental `.h5ad` gene IDs (`Ensembl` → uppercase `HGNC` symbols) to CellGemma’s 19,881 coding genes and `PIE_arc_vcc_25`’s 12,286 genes.
   - Compute micro-pseudobulks ($k=3$ to $k=20$ cells per cell type/stage using 50D PCA balanced $k$-means), library-size normalize (`CP10k` / target sum), and apply `log1p`.
   - Format the top $K=1,000$ expressed genes (`expr > 0`, descending) as CellGemma `Source:` cell sentences.
3. **Baseline & Cross-Context Perturbation Simulation:**
   - Benchmark CellGemma on held-out `ARC_H1_VAL` (`44` knockdown genes, e.g., `DOT1L`, `EHMT1`, `SMARCB1`, `PAXIP1`, `IGF1R`, `CXCL12`, `KRT18`) using `decoders/vcc/` and `kg_sentences.json` STRING PPI conditioning.
   - Inject chromatin/lineage regulator knockdowns (`DOT1L`, `EHMT1`, `SMARCB1`, `PAXIP1`) into developmental progenitor states (fetal kidney nephron progenitors, embryonic neural crest, meninges neural progenitors) to measure **predicted lineage-marker shifts** and **trajectory divergence**.
4. **Train a Developmental-Conditioned `ExpressionDecoder`:**
   - Because `decoders/vcc/` is calibrated specifically to H1 hESC control baselines and `ARC_H1` normalization, retrain a lightweight 3-layer MLP decoder (32 hidden units/layer + asymmetric MSE $\alpha=50$) on matched developmental baseline pseudobulks + `PIE_arc_vcc_25` log-fold changes.
5. **Evaluation Metrics:**
   - **Differential Expression & Direction:** Pearson $\Delta$, Cosine similarity, Spearman rank correlation, LFC MAE/MSE, Direction accuracy, and **Overlap@50 / Overlap@100** DEG recovery.
   - **Developmental Biology Validation:** Enrichment of predicted residual DEGs on germ-layer / organogenesis regulons (e.g., neural crest EMT genes, nephrogenesis markers, pluripotency exit markers).
