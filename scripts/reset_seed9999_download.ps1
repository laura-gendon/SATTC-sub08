# Stop duplicate seed9999 downloaders and remove known-bad checkpoint files.
$Root = "D:\NeuroBridge\checkpoints\seed9999"

Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
    ($_.Name -eq "powershell.exe" -and $_.CommandLine -match "download_seed9999_sequential") -or
    ($_.Name -eq "curl.exe" -and $_.CommandLine -match "checkpoints\\seed9999|NeuroBridge\\checkpoints\\seed9999")
} | ForEach-Object {
    Write-Host "Stop PID $($_.ProcessId)"
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}

Start-Sleep -Seconds 2
Remove-Item "D:\NeuroBridge\tmp\download_seed9999.lock" -Force -ErrorAction SilentlyContinue

# Corrupt intra sub-09 (~188MB); restart sub-10 partial
Remove-Item "$Root\intra\sub-09-seed9999\checkpoint_test_best.pth" -Force -ErrorAction SilentlyContinue
Remove-Item "$Root\intra\sub-10-seed9999\checkpoint_test_best.pth.part" -Force -ErrorAction SilentlyContinue

Write-Host "Reset done. Start one download:"
Write-Host "  powershell -NoProfile -ExecutionPolicy Bypass -File D:\git\NeuroBridge\scripts\download_seed9999_sequential.ps1"
