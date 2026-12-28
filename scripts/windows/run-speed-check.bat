@echo off
rem How fast is one word with 4, 6, 7 or 8 threads, with and without read-ahead? And same answers?
rem Writes result-speed.txt here; downloads nothing.
cd /d "%~dp0"
set "MODEL=%USERPROFILE%\.ollama\models\blobs\sha256-8ecb5d4ad6172c63f9cbf1a07a04e525985a8a11a6e516da02b674c4010de716"
if not exist "%MODEL%" (echo The gpt-oss model file was not found: "%MODEL%" & pause & exit /b 1)
if not exist ate-speed-check.exe (echo Put this script in the folder that has ate-speed-check.exe. & pause & exit /b 1)
echo Quit Ollama, the browser and other programs first, and do not use the NUC while this runs.
echo About 10 minutes. One line appears each time a setting has been timed, 36 lines in all.
echo.
ate-speed-check.exe "%MODEL%" shortcut-prompts.txt
if errorlevel 1 (echo It did not finish. Send the text above. & pause & exit /b 1)
findstr /C:"fastest on average" result-speed.txt >nul || echo WARNING: no result was written.
echo.
echo Done. Send the file result-speed.txt from this folder.
pause
