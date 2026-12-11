param([Parameter(ValueFromRemainingArguments=$true)][string[]]$Inputs)

if (-not $Inputs -or $Inputs.Count -eq 0) {
    Write-Host "Usage: combine-to-mkv.ps1 <folder> | <file1.flac|.aac|.ogg> <file2> ..." -ForegroundColor Red
    exit 1
}

$ErrorActionPreference = 'Stop'
$ffmpeg = Join-Path $PSScriptRoot '..\tools\ffmpeg\ffmpeg.exe'

if (-not (Test-Path -LiteralPath $ffmpeg)) {
    Write-Host "ffmpeg not found at $ffmpeg" -ForegroundColor Red
    exit 1
}

$exts = @('.flac', '.aac', '.ogg')
$flacs = @()
foreach ($p in $Inputs) {
    $p = $p.TrimEnd('\','"')
    if (-not (Test-Path -LiteralPath $p)) {
        Write-Host "Skipping (not found): $p" -ForegroundColor Yellow
        continue
    }
    $item = Get-Item -LiteralPath $p
    if ($item.PSIsContainer) {
        $flacs += Get-ChildItem -LiteralPath $item.FullName -File | Where-Object { $exts -contains $_.Extension.ToLower() }
    } elseif ($exts -contains $item.Extension.ToLower()) {
        $flacs += $item
    } else {
        Write-Host "Skipping (not .flac/.aac/.ogg): $($item.Name)" -ForegroundColor Yellow
    }
}

$flacs = $flacs | Sort-Object FullName -Unique | Sort-Object Name
if ($flacs.Count -eq 0) {
    Write-Host "No .flac/.aac/.ogg files found." -ForegroundColor Red
    exit 1
}

Write-Host "Found $($flacs.Count) audio file(s):"
$flacs | ForEach-Object { Write-Host "  $($_.Name)" }

$ffargs = @()
foreach ($f in $flacs) { $ffargs += @('-i', $f.FullName) }
for ($i = 0; $i -lt $flacs.Count; $i++) { $ffargs += @('-map', "${i}:a") }
$ffargs += @('-ac', '1', '-c:a', 'flac')
for ($i = 0; $i -lt $flacs.Count; $i++) {
    $title = $flacs[$i].BaseName -replace '^\d+-', ''
    $ffargs += @("-metadata:s:a:$i", "title=$title")
}

$outDir = $flacs[0].DirectoryName
$outName = Split-Path -Leaf $outDir
$output = Join-Path $outDir "$outName.mkv"
$ffargs += @('-y', $output)

Write-Host ""
Write-Host "Writing: $output"
Write-Host ""

& $ffmpeg @ffargs
if ($LASTEXITCODE -ne 0) {
    Write-Host "ffmpeg failed (exit $LASTEXITCODE)" -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "Done: $output" -ForegroundColor Green
