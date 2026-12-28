@echo off
rem Which of ATE's speed-ups apply to each model you have, and why not the others. Reads only the header
rem of each model file: a few seconds, nothing loaded, nothing downloaded. Writes result-report.txt here.
rem You can also drag one .gguf file onto this script.
cd /d "%~dp0"
if not exist ate-model-report.exe (echo Put this script in the folder that has ate-model-report.exe. & pause & exit /b 1)
del result-report.txt 2>nul
if not "%~1"=="" goto one
set "BLOBS=%USERPROFILE%\.ollama\models\blobs"
if defined OLLAMA_MODELS set "BLOBS=%OLLAMA_MODELS%\blobs"
for %%f in ("%BLOBS%\sha256-*") do ate-model-report.exe "%%f" result-report.txt
goto done
:one
ate-model-report.exe "%~1" result-report.txt
:done
if not exist result-report.txt (echo No model file was found. & pause & exit /b 1)
echo.
echo Done. Send the file result-report.txt from this folder.
pause
