@echo off
rem How often would a first look through a small copy of the word table change the word picked?
rem The model answers ten short prompts (shortcut-prompts.txt). Writes result-shortcut.txt; downloads nothing.
cd /d "%~dp0"
set "MODEL=%USERPROFILE%\.ollama\models\blobs\sha256-8ecb5d4ad6172c63f9cbf1a07a04e525985a8a11a6e516da02b674c4010de716"
if not exist "%MODEL%" (echo The gpt-oss model file was not found: "%MODEL%" & pause & exit /b 1)
if not exist ate-shortcut-check.exe (echo Put this script in the folder that has ate-shortcut-check.exe. & pause & exit /b 1)
set ATE_ATTN=1
set ATE_PACK=1
set ATE_GEMV=0
set ATE_ENGLISH=0
set ATE_TIMING=0
echo Quit Ollama and close other programs first.
echo This takes about 10 to 20 minutes. Leave it running.
echo.
if exist result-shortcut.txt del result-shortcut.txt
ate-shortcut-check.exe "%MODEL%" shortcut-prompts.txt 150
echo.
if exist result-shortcut.txt (echo Done. Send the file result-shortcut.txt from this folder.) else (echo It did not finish. Copy the text above and send it.)
pause
