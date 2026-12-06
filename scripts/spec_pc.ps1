# powershell -ExecutionPolicy Bypass -File scripts\spec_pc.ps1

$out = Join-Path $PSScriptRoot "..\docs\spec_pc.txt"

& {
  "=== Plyta glowna ==="
  Get-CimInstance Win32_BaseBoard | ForEach-Object { "$($_.Manufacturer) $($_.Product)" }

  "=== Komputer (model) ==="
  Get-CimInstance Win32_ComputerSystem | ForEach-Object { "$($_.Manufacturer) $($_.Model)" }

  "=== CPU ==="
  Get-CimInstance Win32_Processor | ForEach-Object {
    "$($_.Name) | rdzenie: $($_.NumberOfCores), watki: $($_.NumberOfLogicalProcessors)"
  }

  "=== RAM ==="
  $ram = Get-CimInstance Win32_PhysicalMemory
  "Razem: {0} GB" -f [math]::Round(($ram | Measure-Object Capacity -Sum).Sum / 1GB)
  $ram | ForEach-Object {
    "{0} GB, {1} MT/s, {2} {3}" -f [math]::Round($_.Capacity / 1GB), $_.ConfiguredClockSpeed, $_.Manufacturer, $_.PartNumber
  }

  "=== GPU ==="
  $vendors = @{
    "1043" = "ASUS"; "1462" = "MSI"; "1458" = "Gigabyte"; "3842" = "EVGA"; "19DA" = "Zotac";
    "196E" = "PNY"; "1569" = "Palit"; "10B0" = "Gainward"; "1B4C" = "KFA2/Galax";
    "7377" = "Colorful"; "10DE" = "NVIDIA (Founders Edition)"; "1849" = "ASRock"
  }
  Get-CimInstance Win32_VideoController | Where-Object Name -like "*NVIDIA*" | ForEach-Object {
    $id = if ($_.PNPDeviceID -match 'SUBSYS_[0-9A-F]{4}([0-9A-F]{4})') { $matches[1] } else { "?" }
    $vendor = if ($vendors[$id]) { $vendors[$id] } else { "nieznany (ID $id)" }
    "$($_.Name) | producent karty: $vendor"
  }

  "=== Dyski ==="
  Get-PhysicalDisk | ForEach-Object {
    "{0} | {1} | {2} GB" -f $_.FriendlyName, $_.MediaType, [math]::Round($_.Size / 1GB)
  }

  "=== Windows ==="
  $w = Get-ItemProperty "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion"
  "$($w.ProductName) $($w.DisplayVersion) (build $($w.CurrentBuild).$($w.UBR))"

  "=== Sterownik NVIDIA ==="
  nvidia-smi | Select-String "Driver Version"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

  "=== Python ==="
  python --version

  "=== pip freeze ==="
  pip freeze
} *>&1 | Out-File -Encoding utf8 $out

Write-Host "Zapisano: $out"
