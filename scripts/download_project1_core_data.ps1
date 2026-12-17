$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
New-Item -ItemType Directory -Force -Path "$Root\data\cellgemma_vcc\decoders\vcc","$Root\data\vcc_metadata","$Root\data\pie_arc_vcc_25\de","$Root\data\pie_arc_vcc_25\preprocessed","$Root\data\developmental_atlases" | Out-Null

$Downloads = @(
    @{ Url="https://huggingface.co/google/cellgemma-e4b/resolve/main/README.md"; Out="$Root\data\cellgemma_vcc\README.md" },
    @{ Url="https://huggingface.co/google/cellgemma-e4b/resolve/main/config.json"; Out="$Root\data\cellgemma_vcc\config.json" },
    @{ Url="https://huggingface.co/google/cellgemma-e4b/resolve/main/generation_config.json"; Out="$Root\data\cellgemma_vcc\generation_config.json" },
    @{ Url="https://huggingface.co/google/cellgemma-e4b/resolve/main/tokenizer_config.json"; Out="$Root\data\cellgemma_vcc\tokenizer_config.json" },
    @{ Url="https://huggingface.co/google/cellgemma-e4b/resolve/main/tokenizer.json"; Out="$Root\data\cellgemma_vcc\tokenizer.json" },
    @{ Url="https://huggingface.co/google/cellgemma-e4b/resolve/main/kg_sentences.json"; Out="$Root\data\cellgemma_vcc\kg_sentences.json" },
    @{ Url="https://huggingface.co/google/cellgemma-e4b/resolve/main/controls_sample.json"; Out="$Root\data\cellgemma_vcc\controls_sample.json" },
    @{ Url="https://huggingface.co/google/cellgemma-e4b/resolve/main/decoders/vcc/config.json"; Out="$Root\data\cellgemma_vcc\decoders\vcc\config.json" },
    @{ Url="https://huggingface.co/google/cellgemma-e4b/resolve/main/decoders/vcc/mean_delta_global.json"; Out="$Root\data\cellgemma_vcc\decoders\vcc\mean_delta_global.json" },
    @{ Url="https://huggingface.co/google/cellgemma-e4b/resolve/main/decoders/vcc/model.safetensors"; Out="$Root\data\cellgemma_vcc\decoders\vcc\model.safetensors" },

    @{ Url="https://huggingface.co/datasets/cyrilzakka/arc-institute-virtual-cell-dataset/resolve/main/gene_names.csv"; Out="$Root\data\vcc_metadata\gene_names.csv" },
    @{ Url="https://huggingface.co/datasets/cyrilzakka/arc-institute-virtual-cell-dataset/resolve/main/pert_counts_Validation.csv"; Out="$Root\data\vcc_metadata\pert_counts_Validation.csv" },

    @{ Url="https://huggingface.co/datasets/arcinstitute/PIE_arc_vcc_25/resolve/main/README.md"; Out="$Root\data\pie_arc_vcc_25\README.md" },
    @{ Url="https://huggingface.co/datasets/arcinstitute/PIE_arc_vcc_25/resolve/main/de/competition_train.parquet"; Out="$Root\data\pie_arc_vcc_25\de\competition_train.parquet" },
    @{ Url="https://huggingface.co/datasets/arcinstitute/PIE_arc_vcc_25/resolve/main/de/competition_val.parquet"; Out="$Root\data\pie_arc_vcc_25\de\competition_val.parquet" },
    @{ Url="https://huggingface.co/datasets/arcinstitute/PIE_arc_vcc_25/resolve/main/preprocessed/contexts.yaml"; Out="$Root\data\pie_arc_vcc_25\preprocessed\contexts.yaml" },
    @{ Url="https://huggingface.co/datasets/arcinstitute/PIE_arc_vcc_25/resolve/main/preprocessed/ctrl_means.npy"; Out="$Root\data\pie_arc_vcc_25\preprocessed\ctrl_means.npy" },
    @{ Url="https://huggingface.co/datasets/arcinstitute/PIE_arc_vcc_25/resolve/main/preprocessed/ctx_ids.npy"; Out="$Root\data\pie_arc_vcc_25\preprocessed\ctx_ids.npy" },
    @{ Url="https://huggingface.co/datasets/arcinstitute/PIE_arc_vcc_25/resolve/main/preprocessed/delta_p.npy"; Out="$Root\data\pie_arc_vcc_25\preprocessed\delta_p.npy" },
    @{ Url="https://huggingface.co/datasets/arcinstitute/PIE_arc_vcc_25/resolve/main/preprocessed/fdr.npy"; Out="$Root\data\pie_arc_vcc_25\preprocessed\fdr.npy" },
    @{ Url="https://huggingface.co/datasets/arcinstitute/PIE_arc_vcc_25/resolve/main/preprocessed/fold_changes.npy"; Out="$Root\data\pie_arc_vcc_25\preprocessed\fold_changes.npy" },
    @{ Url="https://huggingface.co/datasets/arcinstitute/PIE_arc_vcc_25/resolve/main/preprocessed/lfc_true.npy"; Out="$Root\data\pie_arc_vcc_25\preprocessed\lfc_true.npy" },
    @{ Url="https://huggingface.co/datasets/arcinstitute/PIE_arc_vcc_25/resolve/main/preprocessed/meta.json"; Out="$Root\data\pie_arc_vcc_25\preprocessed\meta.json" },
    @{ Url="https://huggingface.co/datasets/arcinstitute/PIE_arc_vcc_25/resolve/main/preprocessed/pert_ids.npy"; Out="$Root\data\pie_arc_vcc_25\preprocessed\pert_ids.npy" },
    @{ Url="https://huggingface.co/datasets/arcinstitute/PIE_arc_vcc_25/resolve/main/preprocessed/tested.npy"; Out="$Root\data\pie_arc_vcc_25\preprocessed\tested.npy" },

    @{ Url="https://datasets.cellxgene.cziscience.com/4ba08d3c-0f35-49cc-8958-698576ca052d.h5ad"; Out="$Root\data\developmental_atlases\human_fetal_kidney_12275cells.h5ad" },
    @{ Url="https://datasets.cellxgene.cziscience.com/95f3f639-3982-430a-9d20-6fa273b15ba0.h5ad"; Out="$Root\data\developmental_atlases\human_embryonic_meninges_neural_5_13pcw_9286cells.h5ad" },
    @{ Url="https://datasets.cellxgene.cziscience.com/0d0d6b54-a5f9-4537-9b58-d6ad89a189c5.h5ad"; Out="$Root\data\developmental_atlases\human_embryonic_meninges_neural_crest_5_13pcw_6465cells.h5ad" }
)

foreach ($d in $Downloads) {
    Write-Host "Fetching $($d.Out)" -ForegroundColor Cyan
    curl.exe -sSL --fail --retry 5 -C - $d.Url -o $d.Out
}
Write-Host "`nCore data downloaded. To fetch the remaining 5 fetal/embryonic atlases (~7.56 GB), run:" -ForegroundColor Green
Write-Host "  .\download_optional_large_datasets.ps1 -IncludeFetalGonads -IncludeFetalLung -IncludeEmbryonicLimb -IncludeCaoFetal1M"
