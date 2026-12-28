@echo off
rem The chat with both switches on: the word-table shortcut, and English and code only.
cd /d "%~dp0"
set ATE_SHORTCUT=1
set ATE_ENGLISH=1
call start-chat.bat
