# Downloads everything the single-file build ships with into .\bundle\
#   bundle\runtime : ffmpeg.exe, onnxruntime.dll (DirectML build), DirectML.dll, VC++ runtime DLLs
#   bundle\models  : SCRFD, BiSeNet face parsing, GPEN face restore
# Then:  cargo build --release ; cargo run --release --bin pack   ->  dist\RetouchStudio.exe
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$rt = Join-Path $root "bundle\runtime"
$md = Join-Path $root "bundle\models"
$tmp = Join-Path $env:TEMP "retouch_fetch"
New-Item -ItemType Directory -Force $rt, $md, $tmp | Out-Null
Add-Type -AssemblyName System.IO.Compression.FileSystem

function Get-File($url, $out) {
    if (-not (Test-Path $out)) { Write-Host "Downloading $url"; Invoke-WebRequest -Uri $url -OutFile $out -UseBasicParsing }
}
function Copy-FromZip($zip, $entryPath, $dest) {
    $z = [System.IO.Compression.ZipFile]::OpenRead($zip)
    try {
        $e = $z.Entries | Where-Object { $_.FullName -eq $entryPath } | Select-Object -First 1
        if (-not $e) { throw "$entryPath not found in $zip" }
        [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, $dest, $true)
    } finally { $z.Dispose() }
}

# ONNX Runtime with the DirectML execution provider
$ortVer = "1.24.4"
$ortPkg = Join-Path $tmp "ort.$ortVer.zip"
Get-File "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/$ortVer/microsoft.ml.onnxruntime.directml.$ortVer.nupkg" $ortPkg
Copy-FromZip $ortPkg "runtimes/win-x64/native/onnxruntime.dll" (Join-Path $rt "onnxruntime.dll")

# DirectML redistributable
$dmlVer = "1.15.4"
$dmlPkg = Join-Path $tmp "dml.$dmlVer.zip"
Get-File "https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/$dmlVer/microsoft.ai.directml.$dmlVer.nupkg" $dmlPkg
Copy-FromZip $dmlPkg "bin/x64-win/DirectML.dll" (Join-Path $rt "DirectML.dll")
Copy-FromZip $dmlPkg "LICENSE.txt" (Join-Path $rt "DIRECTML-LICENSE.txt")

# ffmpeg (gyan.dev essentials build, GPL)
$ffZip = Join-Path $tmp "ffmpeg-essentials.zip"
Get-File "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" $ffZip
$z = [System.IO.Compression.ZipFile]::OpenRead($ffZip)
$prefix = ($z.Entries | Where-Object { $_.FullName -like "*/bin/ffmpeg.exe" } | Select-Object -First 1).FullName -replace "bin/ffmpeg.exe$", ""
$z.Dispose()
Copy-FromZip $ffZip "${prefix}bin/ffmpeg.exe" (Join-Path $rt "ffmpeg.exe")
Copy-FromZip $ffZip "${prefix}LICENSE" (Join-Path $rt "FFMPEG-LICENSE.txt")

# Microsoft VC++ runtime (needed by onnxruntime.dll; app-local deployment)
foreach ($dll in "vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll") {
    Copy-Item (Join-Path $env:WINDIR "System32\$dll") (Join-Path $rt $dll) -Force
}

# AI models (sizes are checked by the app)
Get-File "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/scrfd_2.5g.onnx" (Join-Path $md "scrfd_2.5g.onnx")
Get-File "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx" (Join-Path $md "resnet18.onnx")
Get-File "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gpen_bfr_256.onnx" (Join-Path $md "gpen_bfr_256.onnx")

Get-ChildItem $rt, $md | Format-Table Name, Length
Write-Host "Done. Next: cargo build --release; cargo run --release --bin pack"
