@echo off
rem How fast is a long prompt read, with the experts taking one word or several at a time? And same answers?
rem Writes result-prompt.txt here; downloads nothing.
cd /d "%~dp0"
set "MODEL=%USERPROFILE%\.ollama\models\blobs\sha256-8ecb5d4ad6172c63f9cbf1a07a04e525985a8a11a6e516da02b674c4010de716"
if not exist "%MODEL%" (echo The gpt-oss model file was not found: "%MODEL%" & pause & exit /b 1)
if not exist ate-moe-check.exe (echo Put this script in the folder that has ate-moe-check.exe. & pause & exit /b 1)
echo Quit Ollama and close other programs first, and do not use the NUC while this runs.
echo Loading takes a minute or two, then each reading takes a minute or two. About 10 minutes in all.
echo.
ate-moe-check.exe "%MODEL%" shortcut-prompts.txt 2048
if errorlevel 1 (echo It did not finish. Send the text above. & pause & exit /b 1)
findstr /C:"words a second" result-prompt.txt >nul || echo WARNING: no result was written.
echo.
echo Done. Send the file result-prompt.txt from this folder.
pause
