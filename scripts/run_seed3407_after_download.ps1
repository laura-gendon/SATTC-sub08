$Root = "D:\NeuroBridge\checkpoints\seed3407"
$ExpIntra = 77464705
$ExpInter = 44193613
$Tol = 0.15
$Py = "D:\Anaconda\envs\neurobridge\python.exe"
$Repo = "D:\git\NeuroBridge"
$Log = "D:\git\NeuroBridge\data\run_seed3407_pipeline.log"

function Log($m) { Add-Content $Log "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m"; Write-Host $m }
function Ok($path, $exp) {
    if (-not (Test-Path $path)) { return $false }
    $len = (Get-Item $path).Length
    $lo = [int64]($exp * (1 - $Tol)); $hi = [int64]($exp * (1 + $Tol))
    return ($len -ge $lo -and $len -le $hi)
}
function AllReady {
    for ($sid = 1; $sid -le 10; $sid++) {
        $s = "{0:D2}" -f $sid
        if (-not (Ok (Join-Path $Root "intra\sub-$s-seed3407\checkpoint_test_best.pth") $ExpIntra)) { return $false }
        if (-not (Ok (Join-Path $Root "inter\sub-$s-seed3407\checkpoint_test_best.pth") $ExpInter)) { return $false }
    }
    return $true
}

Log "Waiting for seed3407 checkpoints..."
while (-not (AllReady)) {
    $n = 0
    for ($sid = 1; $sid -le 10; $sid++) {
        $s = "{0:D2}" -f $sid
        if (Ok (Join-Path $Root "intra\sub-$s-seed3407\checkpoint_test_best.pth") $ExpIntra) { $n++ }
        if (Ok (Join-Path $Root "inter\sub-$s-seed3407\checkpoint_test_best.pth") $ExpInter) { $n++ }
    }
    Log "  ready $n/20"
    Start-Sleep -Seconds 60
}
Log "Running band ablation..."
Set-Location $Repo
$env:PYTHONPATH = "."
& $Py -u scripts/run_band_ablation_seed3407.py --mode both 2>&1 | ForEach-Object { Log $_ }
Log "Done exit=$LASTEXITCODE"
