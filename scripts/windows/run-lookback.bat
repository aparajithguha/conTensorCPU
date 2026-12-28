@echo off
rem Times the "looking back over the chat" step in several ways. No model is used; downloads nothing.
cd /d "%~dp0"
if not exist ate-attn.exe (echo Put this script in the folder that has ate-attn.exe. & pause & exit /b 1)
echo Quit Ollama, Hotstar and other programs first. This takes a few minutes.
echo.
ate-attn.exe --lookback > result-lookback.txt 2>&1
type result-lookback.txt
echo.
echo Done. Send the file result-lookback.txt from this folder.
pause
