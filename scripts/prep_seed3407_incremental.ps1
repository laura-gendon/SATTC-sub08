$ErrorActionPreference = "Continue"
$py = "D:\Anaconda\envs\neurobridge\python.exe"
$repo = "D:\git\NeuroBridge"
$ExpI = 77464705
$ExpE = 44193613
$loI = [int64]($ExpI * 0.85)
$loE = [int64]($ExpE * 0.85)
Set-Location $repo

function Count-Ok {
    $n = 0
    foreach ($sid in 1..10) {
        $s = "{0:D2}" -f $sid
        foreach ($mode in @("intra", "inter")) {
            $p = "D:\NeuroBridge\checkpoints\seed3407\$mode\sub-$s-seed3407\checkpoint_test_best.pth"
            if (-not (Test-Path $p)) { continue }
            $l = (Get-Item $p).Length
            $lo = if ($mode -eq "intra") { $loI } else { $loE }
            if ($l -ge $lo) { $n++ }
        }
    }
    return $n
}

while ($true) {
    foreach ($sid in 2..10) {
        $s = "{0:D2}" -f $sid
        $ckpt = "D:\NeuroBridge\checkpoints\seed3407\intra\sub-$s-seed3407\checkpoint_test_best.pth"
        $noise = "$repo\data\gaussian-noise_out_seed3407\sub-$s\high_gamma\test.npy"
        if ((Test-Path $ckpt) -and (Get-Item $ckpt).Length -ge $loI -and -not (Test-Path $noise)) {
            Write-Host "PREP noise sub-$s"
            $env:PYTHONPATH = "."
            & $py scripts/run_band_ablation_seed3407.py --skip_eval --sub_ids $sid 2>&1 |
                Out-File -Append "$repo\data\prep_seed3407.log" -Encoding utf8
        }
    }
    $ok = Count-Ok
    if ($ok -ge 20) {
        Write-Host "All ckpts ready ($ok/20), prep watcher exit"
        break
    }
    Start-Sleep 45
}
