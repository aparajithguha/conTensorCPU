@echo off
cd /d "%~dp0"
set "MODEL=%USERPROFILE%\.ollama\models\blobs\sha256-8ecb5d4ad6172c63f9cbf1a07a04e525985a8a11a6e516da02b674c4010de716"
if not exist "%MODEL%" (echo The gpt-oss model file was not found: "%MODEL%" & pause & exit /b 1)
echo This takes about 20 to 40 minutes. It looks idle for long stretches; leave it.
echo.
echo Step 1 of 2: standard code
set ATE_ATTN=0
ate-llama-bench.exe -m "%MODEL%" -dev none -ngl 0 -p 0 -n 128 -d 0,4096 -t 4,8 -r 3 > result-standard.txt 2> log-standard.txt
if not "%errorlevel%"=="0" (echo THE TEST FAILED. Send the file log-standard.txt from this folder. & pause & exit /b 1)
echo Step 2 of 2: new code
set ATE_ATTN=1
ate-llama-bench.exe -m "%MODEL%" -dev none -ngl 0 -p 0 -n 128 -d 0,4096 -t 4,8 -r 3 > result-new.txt 2> log-new.txt
if not "%errorlevel%"=="0" (echo THE TEST FAILED. Send the file log-new.txt from this folder. & pause & exit /b 1)
echo.
echo ===== standard =====
type result-standard.txt
echo ===== new =====
type result-new.txt
findstr /C:"ATE: grouped attention active" log-new.txt || echo WARNING: the new code did not switch on
echo.
echo Done. Copy everything above.
pause
