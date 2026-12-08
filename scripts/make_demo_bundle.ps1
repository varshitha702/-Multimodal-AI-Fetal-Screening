# Builds dist\CarmentaAI-demo.zip: the code (git-tracked files), the trained models (the .pth files are not in git)
# and a demo_samples folder with dataset images that each give a different result. Copy the zip to another
# laptop, unzip, double-click start_carmentaai.bat.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\make_demo_bundle.ps1
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Stage = Join-Path $Root "dist\CarmentaAI-demo"
$Zip = Join-Path $Root "dist\CarmentaAI-demo.zip"
if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
if (Test-Path $Zip) { Remove-Item -Force $Zip }
New-Item -ItemType Directory -Force $Stage | Out-Null

Write-Host "Copying git-tracked files"
foreach ($f in (git ls-files)) {
    $dst = Join-Path $Stage $f
    New-Item -ItemType Directory -Force (Split-Path -Parent $dst) | Out-Null
    Copy-Item -LiteralPath $f -Destination $dst
}

Write-Host "Copying trained models"
foreach ($m in @("outputs\hc18_unet_best.pth", "outputs\plane_classifier_best.pth", "outputs\heart_unet_best.pth")) {
    if (-not (Test-Path $m)) { throw "Missing $m" }
    Copy-Item $m (Join-Path $Stage $m)
}

Write-Host "Copying demo images"
$Samples = Join-Path $Stage "demo_samples"
New-Item -ItemType Directory -Force $Samples | Out-Null
$images = [ordered]@{
    "0_HEART_typical_FOCUS_test_008.png"  = "data\raw\FOCUS\testing\images\008.png"
    "0_HEART_hardest_FOCUS_test_044.png"  = "data\raw\FOCUS\testing\images\044.png"
    "1_PASS_544_HC.png"              = "data\raw\HC18\training_set\544_HC.png"
    "2_WARN_withheld_006_HC.png"     = "data\raw\HC18\training_set\006_HC.png"
    "3_PASS_low_reliability_794_HC.png" = "data\raw\HC18\training_set\794_HC.png"
    "4_WARN_femur_Patient00647.png"  = "data\raw\FETAL_PLANES_DB\Images\Patient00647_Plane5_1_of_1.png"
}
foreach ($k in $images.Keys) {
    if (-not (Test-Path $images[$k])) { throw "Missing $($images[$k])" }
    Copy-Item $images[$k] (Join-Path $Samples $k)
}
# Pregnancy monitor recordings (same files as the "Try a sample" buttons) + one heart-sound WAV
$Preg = Join-Path $Samples "pregnancy"
New-Item -ItemType Directory -Force $Preg | Out-Null
foreach ($f in @("ctg_CTU-UHB_1004_stage1.csv", "ctg_CTU-UHB_1007_stage1.csv", "heartbeat_Matonia_B1_05_60s.csv", "ATTRIBUTION.md")) {
    Copy-Item (Join-Path "frontend\public\samples" $f) (Join-Path $Preg $f)
}
if (-not (Test-Path "dataaw\sufhsdb1.wav")) { throw "Missing dataaw\sufhsdb1.wav" }
Copy-Item "dataaw\sufhsdb1.wav" (Join-Path $Preg "heartsound_SUFHSDB_f1.wav")
Copy-Item "docs\demo_samples_README.txt" (Join-Path $Samples "README.txt")

Write-Host "Zipping"
Compress-Archive -Path $Stage -DestinationPath $Zip -CompressionLevel Optimal
Remove-Item -Recurse -Force $Stage
$mb = [math]::Round((Get-Item $Zip).Length / 1MB, 1)
Write-Host "Done: $Zip ($mb MB)" -ForegroundColor Green
