@echo off
rem The chat with the word-table shortcut on: all words are scored roughly first, then the best 4000 in full.
rem start-chat.bat has it on too; to turn it off, change the line in that file.
cd /d "%~dp0"
set ATE_SHORTCUT=1
call start-chat.bat
