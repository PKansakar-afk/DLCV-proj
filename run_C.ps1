# run_C.ps1 - apply FastCUT generator C to the clean test crops, then collect the results.
# Run from anywhere:  powershell -ExecutionPolicy Bypass -File .\run_C.ps1
# Stops at the first problem and tells you what to send back.

$py    = "C:\learning-to-degrade\.venv\Scripts\python.exe"
$res   = "C:\dlcv_data\cut_results"
$fake  = "$res\ff2phone\test_latest\images\fake_B"
$expected = 6520   # 2,520 FF++ test + 4,000 Celeb-DF test crops

Write-Host ("Start: " + (Get-Date))

# --- Step 1: apply C (reads trainA/trainB/testA/testB hard links in C:\dlcv_data\cut) ---
Push-Location C:\cut
& $py test.py --dataroot C:\dlcv_data\cut --name ff2phone --CUT_mode FastCUT --phase test --preprocess none --num_test 100000 --results_dir $res --gpu_ids 0 --epoch latest
$code = $LASTEXITCODE
Pop-Location
if ($code -ne 0) {
    Write-Host "test.py failed (exit code $code). Please send me the last 15 lines printed above."
    exit 1
}
Write-Host ("test.py finished: " + (Get-Date))

# --- Sanity check: number of generated images ---
if (-not (Test-Path $fake)) {
    Write-Host "Folder not found: $fake"
    Write-Host "Please send me the output of:  Get-ChildItem $res -Recurse -Directory | Select-Object -First 20 FullName"
    exit 1
}
$n = (Get-ChildItem $fake -File).Count
Write-Host "fake_B images: $n (expected $expected)"
if ($n -ne $expected) {
    Write-Host "Count differs from expected, so I am NOT running collect_C.py. Please send me this line and the last 15 lines above."
    exit 1
}

# --- Step 2: collect into degraded\C and labels_degraded.csv, write preview_C.png ---
Set-Location C:\learning-to-degrade
& $py collect_C.py --data C:\dlcv_data --results $fake
if ($LASTEXITCODE -ne 0) {
    Write-Host "collect_C.py failed (exit code $LASTEXITCODE). Please send me the last 15 lines printed above."
    exit 1
}

Write-Host ("Done: " + (Get-Date))
Write-Host "Next: send me this file ->  C:\dlcv_data\degraded\preview_C.png"
