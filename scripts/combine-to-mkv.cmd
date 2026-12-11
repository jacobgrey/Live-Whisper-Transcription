@echo off
if "%~1"=="" (
    echo Drag a folder OR one-or-more .flac / .aac / .ogg files onto this script.
    pause
    exit /b 1
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0combine-to-mkv.ps1" %*
echo.
pause
