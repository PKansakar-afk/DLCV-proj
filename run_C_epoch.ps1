# run_C_epoch.ps1 - re-apply generator C with a CHOSEN checkpoint epoch to the clean test crops,
# replace the epoch-40 version of recipe C, and write a fresh preview_C.png.
# Usage (from anywhere):
#   powershell -ExecutionPolicy Bypass -File .\run_C_epoch.ps1 -Epoch 2
# Nothing is deleted: the old epoch-40 C images, labels file and preview are moved to a backup folder.

param([int]$Epoch = 2)

$py       = "C:\learning-to-degrade\.venv\Scripts\python.exe"
$data     = "C:\dlcv_data"
$res      = "$data\cut_results"
$fake     = "$res\ff2phone\test_$Epoch\images\fake_B"
$ckpt     = "C:\cut\checkpoints\ff2phone\${Epoch}_net_G.pth"
$labels   = "$data\degraded\labels_degraded.csv"
$expected = 6520    # 2,520 FF++ test + 4,000 Celeb-DF test crops

Write-Host ("Epoch $Epoch - start: " + (Get-Date))
if (-not (Test-Path $ckpt)) { Write-Host "Checkpoint not found: $ckpt"; exit 1 }

# --- 1. apply C (this epoch) to the clean test crops ---
Push-Location C:\cut
& $py test.py --dataroot "$data\cut" --name ff2phone --CUT_mode FastCUT --phase test --preprocess none --num_test 100000 --results_dir $res --gpu_ids 0 --epoch $Epoch
$code = $LASTEXITCODE
Pop-Location
if ($code -ne 0) { Write-Host "test.py failed (exit code $code). Send me the last 15 lines printed above."; exit 1 }

if (-not (Test-Path $fake)) { Write-Host "Folder not found: $fake"; exit 1 }
$n = (Get-ChildItem $fake -File).Count
Write-Host "fake_B images: $n (expected $expected)"
if ($n -ne $expected) { Write-Host "Count differs, NOT collecting. Send me this line and the last 15 lines above."; exit 1 }

# --- 2. back up the current recipe-C state (moves, never deletes) ---
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$bak = "$data\backup_C_$stamp"
New-Item -ItemType Directory -Path $bak | Out-Null
Copy-Item $labels "$bak\labels_degraded.csv"
if (Test-Path "$data\degraded\preview_C.png") { Move-Item "$data\degraded\preview_C.png" "$bak\preview_C.png" }
if (Test-Path "$data\degraded\C") { Move-Item "$data\degraded\C" "$bak\C" }
$before = (Get-Content $labels | Measure-Object -Line).Lines
Write-Host "Backed up old C to $bak  (labels rows before: $before)"

# --- 3. collect the new outputs ---
Set-Location C:\learning-to-degrade
& $py collect_C.py --data $data --results $fake
if ($LASTEXITCODE -ne 0) { Write-Host "collect_C.py failed (exit code $LASTEXITCODE). Send me the last 15 lines above."; exit 1 }

# --- 4. check that C rows were replaced, not appended twice ---
$after = (Get-Content $labels | Measure-Object -Line).Lines
Write-Host "labels rows after: $after"
if ($after -ne $before) {
    Copy-Item "$bak\labels_degraded.csv" $labels -Force
    Write-Host "Row count changed ($before -> $after): collect_C.py appends instead of replacing."
    Write-Host "I restored the old labels file. Please attach collect_C.py to your next message so I can fix it."
    exit 1
}

Write-Host ("Done: " + (Get-Date))
Write-Host "Next: send me  C:\dlcv_data\degraded\preview_C.png"
