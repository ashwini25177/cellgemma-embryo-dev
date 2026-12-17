param(
    [switch]$IncludeFetalGonads,
    [switch]$IncludeFetalLung,
    [switch]$IncludeEmbryonicLimb,
    [switch]$IncludeCaoFetal1M,
    [switch]$IncludeModelWeights,
    [switch]$IncludeRawVCC
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$FreeGB = [math]::Round((Get-PSDrive C).Free / 1GB, 2)
Write-Host "Workspace root: $Root | Free C: drive space: $FreeGB GB" -ForegroundColor Cyan

$Queue = @()

if ($IncludeFetalGonads) {
    $Queue += @{ Name="Human embryonic female gonad (21,049 cells, 273 MB)"; Url="https://datasets.cellxgene.cziscience.com/485304df-2065-48a6-8c16-3ff536e21eee.h5ad"; Out="$Root\data\developmental_atlases\human_embryonic_female_gonad_21049cells.h5ad" }
    $Queue += @{ Name="Human embryonic male gonad (31,749 cells, 362 MB)"; Url="https://datasets.cellxgene.cziscience.com/ac7034f8-a5d5-4ab7-ac05-06e951f461c8.h5ad"; Out="$Root\data\developmental_atlases\human_embryonic_male_gonad_31749cells.h5ad" }
}
if ($IncludeFetalLung) {
    $Queue += @{ Name="Human fetal lung atlas All cells (71,752 cells, 897 MB)"; Url="https://datasets.cellxgene.cziscience.com/c961f0d3-15cd-481a-b167-d356ccf6659a.h5ad"; Out="$Root\data\developmental_atlases\human_fetal_lung_all_71752cells.h5ad" }
}
if ($IncludeEmbryonicLimb) {
    $Queue += @{ Name="Human embryonic limb scRNAseq (125,955 cells, 1.51 GB)"; Url="https://datasets.cellxgene.cziscience.com/c3b2465f-5ed0-419a-8a90-415139fae18e.h5ad"; Out="$Root\data\developmental_atlases\human_embryonic_limb_125955cells.h5ad" }
}
if ($IncludeCaoFetal1M) {
    $Queue += @{ Name="Cao et al. Survey of human embryonic development 1M subset (4.71 GB)"; Url="https://datasets.cellxgene.cziscience.com/f6271b1a-71f7-4c4e-a109-c9949ac42bc1.h5ad"; Out="$Root\data\developmental_atlases\cao_human_fetal_1M_subset.h5ad" }
}
if ($IncludeModelWeights) {
    $Queue += @{ Name="CellGemma model index.json"; Url="https://huggingface.co/google/cellgemma-e4b/resolve/main/model.safetensors.index.json"; Out="$Root\data\cellgemma_vcc\model.safetensors.index.json" }
    $Queue += @{ Name="CellGemma shard 1/3 (4.95 GB)"; Url="https://huggingface.co/google/cellgemma-e4b/resolve/main/model-00001-of-00003.safetensors"; Out="$Root\data\cellgemma_vcc\model-00001-of-00003.safetensors" }
    $Queue += @{ Name="CellGemma shard 2/3 (6.07 GB)"; Url="https://huggingface.co/google/cellgemma-e4b/resolve/main/model-00002-of-00003.safetensors"; Out="$Root\data\cellgemma_vcc\model-00002-of-00003.safetensors" }
    $Queue += @{ Name="CellGemma shard 3/3 (4.44 GB)"; Url="https://huggingface.co/google/cellgemma-e4b/resolve/main/model-00003-of-00003.safetensors"; Out="$Root\data\cellgemma_vcc\model-00003-of-00003.safetensors" }
}
if ($IncludeRawVCC) {
    $Queue += @{ Name="Raw VCC adata_Training.h5ad (15.48 GB)"; Url="https://huggingface.co/datasets/cyrilzakka/arc-institute-virtual-cell-dataset/resolve/main/adata_Training.h5ad"; Out="$Root\data\vcc_metadata\adata_Training.h5ad" }
}

if ($Queue.Count -eq 0) {
    Write-Host "No optional flags selected. Example usage:" -ForegroundColor Yellow
    Write-Host "  .\download_optional_large_datasets.ps1 -IncludeFetalGonads -IncludeFetalLung"
    Write-Host "Available switches: -IncludeFetalGonads, -IncludeFetalLung, -IncludeEmbryonicLimb, -IncludeCaoFetal1M, -IncludeModelWeights, -IncludeRawVCC"
    exit 0
}

foreach ($Item in $Queue) {
    Write-Host "`nDownloading: $($Item.Name)" -ForegroundColor Green
    curl.exe -L --fail --retry 5 -C - $Item.Url -o $Item.Out
}
