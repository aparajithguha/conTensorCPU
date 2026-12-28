@echo off
rem The same chat server, with llama.cpp's guesser on. It needs no extra download: it guesses words that
rem already appeared in the chat, and the model checks several of them at once. At most 16 per step,
rem because the fast attention takes up to 32 words at a time.
setlocal
set "ATE_EXTRA=--spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 16"
call "%~dp0start-chat.bat"
