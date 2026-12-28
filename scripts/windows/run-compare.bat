@echo off
rem Today's setup against 8-bit and 4-bit attention weights: speed, and do the answers change?
rem Writes result-compare.txt and answers-compare.txt here; downloads nothing and changes no model file.
cd /d "%~dp0"
set "MODEL=%USERPROFILE%\.ollama\models\blobs\sha256-8ecb5d4ad6172c63f9cbf1a07a04e525985a8a11a6e516da02b674c4010de716"
if not exist "%MODEL%" (echo The gpt-oss model file was not found: "%MODEL%" & pause & exit /b 1)
if not exist ate-quality-check.exe (echo Put this script in the folder that has ate-quality-check.exe. & pause & exit /b 1)
echo Quit Ollama, the browser and other programs first, and do not use the NUC while this runs.
echo Ten tasks, three setups each. About 40 minutes, perhaps an hour. Progress is shown per task.
echo.
ate-quality-check.exe "%MODEL%"
if errorlevel 1 (echo It did not finish. Send the text above. & pause & exit /b 1)
findstr /C:"SUMMARY" result-compare.txt >nul || echo WARNING: no result was written.
echo.
echo Done. Send the two files result-compare.txt and answers-compare.txt from this folder.
pause
