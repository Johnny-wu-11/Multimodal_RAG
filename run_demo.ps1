[CmdletBinding()]
param(
    [string]$BootstrapPython = "py",
    [string]$BootstrapArgs = "-3.12",
    [string]$VenvPath = ".venv_demo",
    [string]$AnnotationFile = "annotation_set.json",
    [string]$GraphOutput = "results/demo_run/evidence_graph.pkl",
    [string]$IndexOutput = "results/demo_run/evidence_graph_index.json",
    [string]$CsvOutput = "results/demo_run/router_eda_data.csv",
    [switch]$Setup
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$venvPython = Join-Path $projectRoot "$VenvPath\Scripts\python.exe"
$requirementsFile = Join-Path $projectRoot "demo_requirements.txt"

if ($Setup) {
    if (-not (Test-Path $venvPython)) {
        Write-Host "[setup] creating venv at $VenvPath"
        & $BootstrapPython $BootstrapArgs -m venv $VenvPath
    }

    Write-Host "[setup] upgrading pip"
    & $venvPython -m pip install --upgrade pip

    Write-Host "[setup] installing demo dependencies"
    & $venvPython -m pip install -r $requirementsFile
}

if (-not (Test-Path $venvPython)) {
    throw "Virtual environment not found at '$VenvPath'. Run .\\run_demo.ps1 -Setup first."
}

Write-Host "[run] building evidence graph"
& $venvPython build_evidence_graph.py `
    --graph-output $GraphOutput `
    --index-output $IndexOutput

Write-Host "[run] running router EDA"
& $venvPython run_router_eda.py `
    --annotation-file $AnnotationFile `
    --graph-path $GraphOutput `
    --graph-index $IndexOutput `
    --output-file $CsvOutput

Write-Host "[done] outputs written to $(Split-Path -Parent $CsvOutput)"
