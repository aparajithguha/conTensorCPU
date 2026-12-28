@echo off
rem Builds ate and runs its tests on Windows. No downloads, no admin needed.
setlocal
cd /d "%~dp0.."

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :notools
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR goto :notools

set "CMAKEBIN=%VSDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
if not exist "%CMAKEBIN%\cmake.exe" goto :notools

"%CMAKEBIN%\cmake.exe" -S . -B build-win -A x64 || goto :failed
"%CMAKEBIN%\cmake.exe" --build build-win --config Release || goto :failed
"%CMAKEBIN%\ctest.exe" --test-dir build-win -C Release --output-on-failure || goto :testfailed
echo.
echo BUILD AND TESTS PASSED. Next: scripts\run_phase0.bat
exit /b 0

:notools
echo Visual Studio Build Tools with C++ and CMake were not found.
echo See docs\PHASE0.md, step 1.
exit /b 1
:failed
echo.
echo BUILD FAILED. Copy the lines above and send them back.
exit /b 1
:testfailed
echo.
echo The build worked but a test failed. Copy the lines above and send them back.
exit /b 1
