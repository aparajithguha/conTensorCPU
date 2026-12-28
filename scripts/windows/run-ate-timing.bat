@echo off
rem Times every part of the work for one word on your own gpt-oss file, with the standard math and with the
rem packed weight tables, twice each in turn. Nothing on disk is changed or downloaded.
cd /d "%~dp0"
set "MODEL=%USERPROFILE%\.ollama\models\blobs\sha256-8ecb5d4ad6172c63f9cbf1a07a04e525985a8a11a6e516da02b674c4010de716"
if not exist "%MODEL%" (echo The gpt-oss model file was not found: "%MODEL%" & pause & exit /b 1)
set ATE_ATTN=1
set ATE_GEMV=0
echo Quit Ollama and close other programs first, and do not use the NUC while this runs. About 10 minutes.
echo Reading the model file once, so that every run starts from memory...
set ATE_TIMING=0
set ATE_PACK=0
ate-llama-bench.exe -m "%MODEL%" -dev none -ngl 0 -t 8 -p 0 -n 8 -r 1 >nul 2>&1
if errorlevel 1 (echo The program could not run. Send this text. & pause & exit /b 1)
set ATE_TIMING=1
for %%R in (1 2) do (
  echo.
  echo ===================== standard math, turn %%R =====================
  set ATE_PACK=0
  call :run
  echo.
  echo ===================== packed weights, turn %%R =====================
  set ATE_PACK=1
  call :run
)
echo.
echo Done. Copy all the text in this window and send it.
pause
exit /b 0

:run
ate-llama-bench.exe -m "%MODEL%" -dev none -ngl 0 -t 8 -p 0 -n 48 -r 5
if errorlevel 1 echo This run failed. Send this text.
exit /b 0
