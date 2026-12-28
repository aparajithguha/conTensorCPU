@echo off
rem Phase 1: checks the maths, measures ggml at real model shapes and estimates
rem speed. Synthetic weights only: nothing is downloaded and no model is loaded.
rem Usage: scripts\run_phase1.bat
setlocal
cd /d "%~dp0.."

set "EXE=ate.exe"
set "TESTS=ate_tests.exe"
if not exist "%EXE%" set "EXE=build-win\Release\ate.exe"
if not exist "%TESTS%" set "TESTS=build-win\Release\ate_tests.exe"
if not exist "%EXE%" goto :nobuild
if not exist "%TESTS%" goto :nobuild
if not exist reports mkdir reports
if not exist reports\nuc-profile.json goto :noprofile

rem A crash gives a negative code, so compare with 0 instead of "errorlevel 1".
echo === 1 of 5: self-test
"%CD%\%TESTS%"
if not "%ERRORLEVEL%"=="0" goto :failed

echo === 2 of 5: maths checks
"%CD%\%EXE%" validate --out reports\nuc-validate.json
if not "%ERRORLEVEL%"=="0" goto :failed

echo === 3 of 5: tensor benchmark (the long one; needs about 4 GB of free memory)
"%CD%\%EXE%" benchmark tensor --memory-mb 4096 --out reports\nuc-tensor.json
if not "%ERRORLEVEL%"=="0" goto :failed

echo === 4 of 5: the two corrected memory read tests
"%CD%\%EXE%" benchmark memory --out reports\nuc-memory.json
if not "%ERRORLEVEL%"=="0" goto :failed
rem The graphics test may be unavailable; that does not stop the run.
"%CD%\%EXE%" benchmark gpu --out reports\nuc-gpu.json

echo === 5 of 5: estimate
"%CD%\%EXE%" estimate --profile reports\nuc-profile.json --tensor reports\nuc-tensor.json --out reports\nuc-estimate.json > reports\nuc-estimate.txt
if not "%ERRORLEVEL%"=="0" goto :failed
type reports\nuc-estimate.txt
echo.
echo Done. Send back the files in the reports folder.
exit /b 0

:failed
echo.
echo A step failed (code %ERRORLEVEL%). Copy the lines above and send them back,
echo with whatever is in the reports folder.
exit /b 1

:noprofile
echo reports\nuc-profile.json is missing. It comes with the ready-made zip.
exit /b 1

:nobuild
echo ate.exe was not found. Use the ready-made zip, or run scripts\build_windows.bat first.
exit /b 1
