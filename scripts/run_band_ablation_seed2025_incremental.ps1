# Per-subject: wait ckpts -> noise prep -> eval intra+inter (overlaps with download).
$ErrorActionPreference = "Continue"
$Root = "D:\NeuroBridge\checkpoints\seed2025"
$ExpectedIntra = 77464282
$ExpectedInter = 44193126
$Tol = 0.15
$Py = "D:\Anaconda\envs\neurobridge\python.exe"
$RepoDir = "D:\git\NeuroBridge"
$Log = "D:\git\NeuroBridge\data\run_seed2025_incremental.log"

function Log([string]$msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg"
    Add-Content -Path $Log -Value $line -Encoding utf8
    Write-Host $line
}

function Is-Real([string]$path, [int64]$exp) {
    if (-not (Test-Path $path)) { return $false }
    $len = (Get-Item $path).Length
    $lo = [int64]($exp * (1 - $Tol))
    $hi = [int64]($exp * (1 + $Tol))
    if ($len -lt $lo -or $len -gt $hi) { return $false }
    $buf = New-Object byte[] 80
    $fs = [System.IO.File]::OpenRead($path)
    try { $null = $fs.Read($buf, 0, 80) } finally { $fs.Close() }
    $text = [System.Text.Encoding]::ASCII.GetString($buf)
    return -not $text.StartsWith("version https://git-lfs.github.com")
}

function Wait-File([string]$path, [int64]$exp) {
    while (-not (Is-Real $path $exp)) {
        Start-Sleep -Seconds 45
    }
}

Set-Location $RepoDir
$env:PYTHONPATH = "."

Log "Incremental seed2025 ablation started"

for ($sid = 1; $sid -le 10; $sid++) {
    $s = "{0:D2}" -f $sid
    $intra = Join-Path $Root "intra\sub-$s-seed2025\checkpoint_test_best.pth"
    $inter = Join-Path $Root "inter\sub-$s-seed2025\checkpoint_test_best.pth"

    Log "sub-$s waiting intra checkpoint ..."
    Wait-File $intra $ExpectedIntra
    Log "sub-$s intra ckpt OK"

    Log "sub-$s prep (zero skip if exists, gaussian noise seed=2025) ..."
    & $Py -u scripts/run_band_ablation_seed2025.py --mode both --sub_ids $sid --skip_eval 2>&1 | ForEach-Object { Log "  $_" }

    Log "sub-$s waiting inter checkpoint ..."
    Wait-File $inter $ExpectedInter
    Log "sub-$s inter ckpt OK"

    Log "sub-$s eval intra ..."
    & $Py -u scripts/run_band_ablation_seed2025.py --mode intra --sub_ids $sid --skip_prep 2>&1 | ForEach-Object { Log "  $_" }

    Log "sub-$s eval inter ..."
    & $Py -u scripts/run_band_ablation_seed2025.py --mode inter --sub_ids $sid --skip_prep 2>&1 | ForEach-Object { Log "  $_" }
}

Log "All 10 subjects done. Summaries:"
Log "  data/acc_ori_zero_noise_results_intra_seed2025/all_subs_ori_zero_noise_summary.csv"
Log "  data/acc_ori_zero_noise_results_inter_seed2025/all_subs_ori_zero_noise_summary.csv"
