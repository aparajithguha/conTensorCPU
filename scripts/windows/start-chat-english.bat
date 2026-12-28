@echo off
rem The chat with "English and code only" on: words of other scripts are not scored, so a little faster.
rem The model still reads other languages; it cannot write them. Use start-chat.bat to turn this off.
cd /d "%~dp0"
set ATE_ENGLISH=1
call start-chat.bat
