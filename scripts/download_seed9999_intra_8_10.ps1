# Download only seed9999 INTRA sub-08 and sub-09 (fresh, no resume). Validate with torch.
$ErrorActionPreference = "Stop"
$Root = "D:\NeuroBridge\checkpoints\seed9999\intra"
$Log = "D:\NeuroBridge\logs\download_seed9999_intra_8_10.log"
$Repo = "https://media.githubusercontent.com/media/junmoxiao-cloud/2026BMI-/main"
$Expected = 77464282
$Py = "D:\Anaconda\envs\neurobridge\python.exe"

New-Item -ItemType Directory -Force -Path (Split-Path $Log), "D:\NeuroBridge\tmp" | Out-Null
$env:TEMP = "D:\NeuroBridge\tmp"
$env:TMP = "D:\NeuroBridge\tmp"

function Log([string]$msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg"
    Add-Content -Path $Log -Value $line -Encoding utf8
    Write-Host $line
}

function Test-TorchOk([string]$ckptPath) {
    $tmpPy = Join-Path $env:TEMP "check_ckpt_$([guid]::NewGuid().ToString('N')).py"
    @"
from pathlib import Path
import torch
p = Path(r'''$ckptPath''')
assert p.stat().st_size == $Expected, p.stat().st_size
torch.load(p, map_location='cpu', weights_only=False)
print('ok')
"@ | Set-Content -Path $tmpPy -Encoding utf8
    try {
        & $Py $tmpPy 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } finally {
        Remove-Item $tmpPy -Force -ErrorAction SilentlyContinue
    }
}

$jobs = @{
    8 = "NeuroBridge/9999-intra-subjects/20260728-193502-sub-08/checkpoint_test_best.pth"
    9 = "NeuroBridge/9999-intra-subjects/20260728-193823-sub-09/checkpoint_test_best.pth"
}

Log "START intra-only download for sub-08/09 (fresh, no Range)"

foreach ($sid in @(8, 9)) {
    $rel = $jobs[$sid]
    $dir = Join-Path $Root ("sub-{0:D2}-seed9999" -f $sid)
    $dst = Join-Path $dir "checkpoint_test_best.pth"
    $part = "$dst.part"
    New-Item -ItemType Directory -Force -Path $dir | Out-Null

    if ((Test-Path $dst) -and (Test-TorchOk $dst)) {
        Log ("SKIP sub-{0:D2} already torch-ok" -f $sid)
        continue
    }

    Remove-Item $dst, $part -Force -ErrorAction SilentlyContinue
    $url = "$Repo/$rel"
    Log ("GET sub-{0:D2} {1}" -f $sid, $url)
    & curl.exe -L --retry 8 --retry-delay 10 --connect-timeout 120 --max-time 7200 -o $part $url
    if ($LASTEXITCODE -ne 0) {
        Log ("FAIL curl exit {0} for sub-{1:D2}" -f $LASTEXITCODE, $sid)
        continue
    }
    $sz = (Get-Item $part).Length
    if ($sz -ne $Expected) {
        Log ("FAIL size {0} want {1}" -f $sz, $Expected)
        Remove-Item $part -Force -ErrorAction SilentlyContinue
        continue
    }
    Move-Item -Force $part $dst
    if (Test-TorchOk $dst) {
        Log ("OK sub-{0:D2} torch-ok ({1} bytes)" -f $sid, $sz)
    } else {
        Log ("FAIL sub-{0:D2} torch load" -f $sid)
        Remove-Item $dst -Force -ErrorAction SilentlyContinue
    }
}

Log "VERIFY intra 08/09/10"
foreach ($sid in @(8, 9, 10)) {
    $dst = Join-Path $Root ("sub-{0:D2}-seed9999\checkpoint_test_best.pth" -f $sid)
    if ((Test-Path $dst) -and (Test-TorchOk $dst)) {
        Log ("VERIFY OK sub-{0:D2}" -f $sid)
    } else {
        Log ("VERIFY FAIL sub-{0:D2}" -f $sid)
    }
}
Log "DONE intra 08/09 download"
