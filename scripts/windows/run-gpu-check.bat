@echo off
rem Does the built-in Intel GPU help with gpt-oss? Uses standard llama.cpp (Windows Vulkan download), not ATE.
rem Put this script in the folder that has llama-bench.exe. Writes result-gpu.txt here.
cd /d "%~dp0"
if not exist llama-bench.exe (echo Put this script in the folder that has llama-bench.exe. & pause & exit /b 1)
set "MODEL=%USERPROFILE%\.ollama\models\blobs\sha256-8ecb5d4ad6172c63f9cbf1a07a04e525985a8a11a6e516da02b674c4010de716"
if not exist "%MODEL%" (echo The gpt-oss model file was not found: "%MODEL%" & pause & exit /b 1)
set "RUN=llama-bench.exe -m "%MODEL%" -t 8 -p 2048 -n 32 -r 2"

echo GPU seen by llama.cpp: > result-gpu.txt
llama-bench.exe --list-devices >> result-gpu.txt 2>&1

echo 1 of 3: processor only...
echo. >> result-gpu.txt
echo ===== 1. processor only >> result-gpu.txt
%RUN% -dev none >> result-gpu.txt 2>&1

echo 2 of 3: GPU helps with reading the prompt...
echo. >> result-gpu.txt
echo ===== 2. GPU helps with prompt reading >> result-gpu.txt
%RUN% -ngl 0 >> result-gpu.txt 2>&1

echo 3 of 3: GPU does everything (this one may fail, that is fine)...
echo. >> result-gpu.txt
echo ===== 3. GPU does everything >> result-gpu.txt
%RUN% -ngl 99 >> result-gpu.txt 2>&1

echo.
echo Done. Send the file result-gpu.txt from this folder.
pause
