# Wait for seed2025 checkpoints, then run band ablation (prep + eval intra+inter).
$ErrorActionPreference = "Continue"
$Root = "D:\NeuroBridge\checkpoints\seed2025"
$ExpectedIntra = 77464282
$ExpectedInter = 44193126
$Tol = 0.15
$Py = "D:\Anaconda\envs\neurobridge\python.exe"
$RepoDir = "D:\git\NeuroBridge"
$Log = "D:\git\NeuroBridge\data\run_seed2025_pipeline.log"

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

function All-Ready {
    for ($sid = 1; $sid -le 10; $sid++) {
        $s = "{0:D2}" -f $sid
        $intra = Join-Path $Root "intra\sub-$s-seed2025\checkpoint_test_best.pth"
        $inter = Join-Path $Root "inter\sub-$s-seed2025\checkpoint_test_best.pth"
        if (-not (Is-Real $intra $ExpectedIntra)) { return $false }
        if (-not (Is-Real $inter $ExpectedInter)) { return $false }
    }
    return $true
}

Log "Waiting for 20 seed2025 checkpoints under $Root ..."
while (-not (All-Ready)) {
    $n = 0
    for ($sid = 1; $sid -le 10; $sid++) {
        $s = "{0:D2}" -f $sid
        $intra = Join-Path $Root "intra\sub-$s-seed2025\checkpoint_test_best.pth"
        $inter = Join-Path $Root "inter\sub-$s-seed2025\checkpoint_test_best.pth"
        if (Is-Real $intra $ExpectedIntra) { $n++ }
        if (Is-Real $inter $ExpectedInter) { $n++ }
    }
    Log "  checkpoints ready: $n / 20"
    Start-Sleep -Seconds 90
}

Log "All checkpoints ready. Starting run_band_ablation_seed2025.py ..."
Set-Location $RepoDir
$env:PYTHONPATH = "."
& $Py -u scripts/run_band_ablation_seed2025.py --mode both 2>&1 | ForEach-Object { Log $_ }
Log "Pipeline finished with exit $LASTEXITCODE"
