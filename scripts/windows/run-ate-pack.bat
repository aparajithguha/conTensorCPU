@echo off
rem Reads your gpt-oss file, packs its large weight tables tighter in memory, checks that no value
rem changed, and times both ways. Nothing on disk is changed or downloaded.
cd /d "%~dp0"
set "MODEL=%USERPROFILE%\.ollama\models\blobs\sha256-8ecb5d4ad6172c63f9cbf1a07a04e525985a8a11a6e516da02b674c4010de716"
if not exist "%MODEL%" (echo The gpt-oss model file was not found: "%MODEL%" & pause & exit /b 1)
echo Quit Ollama and close other programs first. This takes a few minutes and needs about 6 GB of free memory.
ate-pack.exe --check
if errorlevel 1 (echo The self-test failed. Send this text. & pause & exit /b 1)
ate-pack.exe "%MODEL%" 4 8
if errorlevel 1 (echo The check did not finish properly. Send this text. & pause & exit /b 1)
echo.
echo Done. Copy all the text in this window and send it.
pause
