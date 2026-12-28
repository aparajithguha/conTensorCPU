@echo off
cd /d "%~dp0"
rem Double-click for gpt-oss. Or drag another .gguf model file onto this script (only gpt-oss has been tried).
set "MODEL=%USERPROFILE%\.ollama\models\blobs\sha256-8ecb5d4ad6172c63f9cbf1a07a04e525985a8a11a6e516da02b674c4010de716"
set TEMPLATE=--chat-template-file gpt-oss.jinja
if not "%~1"=="" (set "MODEL=%~1" & set "TEMPLATE=")
if not exist "%MODEL%" (echo The model file was not found: "%MODEL%" & pause & exit /b 1)
echo Loading the model. This can take a minute or two.
echo When you see  listening on http://127.0.0.1:8080  open that address in your browser.
echo Keep this window open while you chat. Close it to stop.
echo.
if defined ATE_EXTRA (echo Guessing ahead is ON.) else (echo Guessing ahead is OFF.)
echo.
if not defined ATE_ENGLISH set ATE_ENGLISH=0
if "%ATE_ENGLISH%"=="1" echo English and code only is ON.
rem word-table shortcut: all words scored roughly, then the best 4000 in full. Change 1 to 0 to switch off.
if not defined ATE_SHORTCUT set ATE_SHORTCUT=1
if "%ATE_SHORTCUT%"=="1" echo Word-table shortcut is ON.
set ATE_ATTN=1
rem packed weight tables: the same numbers in fewer bytes. Change 1 to 0 to switch off.
set ATE_PACK=1
rem From the NUC tests of 2026-12-28. Read-ahead: ask memory for data early (about 5% faster, same answers).
rem Experts take several words at once while a prompt is read (1.39 times faster, same answers).
if not defined ATE_AHEAD set ATE_AHEAD=1024
if not defined ATE_MOE_BATCH set ATE_MOE_BATCH=1
rem writing uses 4 threads (fastest in the test), reading a prompt uses 8
if not defined ATE_THREADS set ATE_THREADS=4
ate-llama-server.exe -m "%MODEL%" --jinja %TEMPLATE% -dev none -ngl 0 -np 1 -c 8192 -t %ATE_THREADS% -tb 8 --cache-ram 1024 --host 127.0.0.1 --port 8080 --cors-origins localhost %ATE_EXTRA%
echo.
echo The chat server has stopped. If you did not close it, copy the text above and send it.
pause
