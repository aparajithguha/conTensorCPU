@echo off
rem Checks the program, then runs the full hardware profile.
rem Creates one temporary file per drive and deletes it.
rem Usage: scripts\run_phase0.bat            (tests the drive holding this folder)
rem        scripts\run_phase0.bat D:\        (also tests drive D)
setlocal
cd /d "%~dp0.."

rem Ready-made programs sit in this folder; ones you built sit under build-win.
set "EXE=ate.exe"
set "TESTS=ate_tests.exe"
if not exist "%EXE%" set "EXE=build-win\Release\ate.exe"
if not exist "%TESTS%" set "TESTS=build-win\Release\ate_tests.exe"
if not exist "%EXE%" goto :nobuild
if not exist "%TESTS%" goto :nobuild
if not exist reports mkdir reports

rem A crash gives a negative code, so compare with 0 instead of "errorlevel 1".
"%CD%\%TESTS%"
if not "%ERRORLEVEL%"=="0" goto :testfailed

set DIRS=--dir reports
:next
if "%~1"=="" goto :run
set DIRS=%DIRS% --dir "%~1\."
shift
goto :next

:run
"%CD%\%EXE%" hardware profile %DIRS% --file-mb 4096 --out reports\nuc-profile.json
set "CODE=%ERRORLEVEL%"
echo.
echo Exit code %CODE%. Send back reports\nuc-profile.json
exit /b %CODE%

:testfailed
echo.
echo The self-test failed (code %ERRORLEVEL%), so the profile was not run.
echo Copy the lines above and send them back.
exit /b 1

:nobuild
echo ate.exe was not found. Use the ready-made zip, or run scripts\build_windows.bat first.
exit /b 1
