@echo off
rem Speed with a long chat: as before, with the word-table shortcut, and with English only too. Twice each.
rem Uses the program already in this folder. Writes result-speed.txt here; downloads nothing.
cd /d "%~dp0"
set "MODEL=%USERPROFILE%\.ollama\models\blobs\sha256-8ecb5d4ad6172c63f9cbf1a07a04e525985a8a11a6e516da02b674c4010de716"
set "OUT=result-speed.txt"
if not exist "%MODEL%" (echo The gpt-oss model file was not found: "%MODEL%" & pause & exit /b 1)
if not exist ate-llama-bench.exe (echo Put this script in the folder that has ate-llama-bench.exe. & pause & exit /b 1)
set ATE_ATTN=1
set ATE_GEMV=0
set ATE_PACK=1
echo Quit Ollama and close other programs first, and do not use the NUC while this runs.
echo It takes a long while and looks idle for long stretches. Leave it running.
echo.
echo Reading the model file once, so that every run starts from memory...
set ATE_TIMING=0
set ATE_ENGLISH=0
set ATE_SHORTCUT=0
ate-llama-bench.exe -m "%MODEL%" -dev none -ngl 0 -t 8 -p 0 -n 8 -r 1 >nul 2>&1
if errorlevel 1 (echo The program could not run. Send this text. & pause & exit /b 1)
set ATE_TIMING=1
type nul > "%OUT%"
for %%R in (1 2) do (
  set ATE_SHORTCUT=0
  set ATE_ENGLISH=0
  call :run as-before %%R
  set ATE_SHORTCUT=1
  call :run shortcut %%R
  set ATE_ENGLISH=1
  call :run shortcut-and-english %%R
)
echo.
type "%OUT%"
findstr /C:"ATE: grouped attention active" "%OUT%" >nul || echo WARNING: the new attention code did not switch on.
findstr /C:"ATE: packed weights active" "%OUT%" >nul || echo WARNING: packing did not switch on.
findstr /C:"ATE: word shortcut active" "%OUT%" >nul || echo WARNING: the shortcut did not switch on.
findstr /C:"ATE: word skipping active" "%OUT%" >nul || echo WARNING: English only did not switch on.
echo.
echo Done. Send the file %OUT% from this folder.
pause
exit /b 0

:run
echo Running %1, turn %2 of 2...
echo ===================== %1, turn %2 ===================== >> "%OUT%"
ate-llama-bench.exe -m "%MODEL%" -dev none -ngl 0 -t 8 -p 0 -n 48 -d 4096 -r 3 >> "%OUT%" 2>&1
if errorlevel 1 (
  echo This run failed. Send the file %OUT%.
  echo RUN FAILED >> "%OUT%"
)
exit /b 0
