@echo off
cd /d "%~dp0"
rem The normal chat with 4-bit attention weights. Test of 2026-12-29: about 23% faster, and it picks the
rem same next word 94 times in 100. start-chat.bat is not changed; use it for the normal chat.
if not exist start-chat.bat (echo Put this file in the folder that has start-chat.bat. & pause & exit /b 1)
set ATE_ATTN_BITS=4
echo 4-BIT CHAT: faster, and answers can differ from the normal chat.
echo After your first message this window should say:  ATE: attention weights in 4 bits active
echo.
call start-chat.bat %*
