@echo off
setlocal EnableExtensions DisableDelayedExpansion
title ATE - Phase 1B - CPU benchmark
pushd "%~dp0" || (echo Extract the entire ZIP to a writable folder first. & pause & exit /b 1)
if not exist "SHA256.txt" (echo Extract all files including SHA256.txt. & goto :fail)
if not exist "phase1b.exe" (echo Please extract the whole ZIP before running. & goto :fail)
echo ATE Phase 1B - GPT-OSS 20B - single-request CPU test
echo Connect AC power. Close Ollama and other heavy applications.
echo Allow about 1 to 1.5 hours. Keep the computer awake until it finishes.
echo.
set "RUN=NUC-%RANDOM%-%RANDOM%"
mkdir "%RUN%" || (echo Cannot create a fresh report folder here. & goto :fail)
cd "%RUN%" || (echo Cannot open result directory. & goto :fail)
set "HASH=@MODEL_HASH@"
if not defined OLLAMA_MODELS set "OLLAMA_MODELS=%USERPROFILE%\.ollama\models"
set "MODEL=%OLLAMA_MODELS%\blobs\sha256-%HASH%"
if not exist "%MODEL%" set "MODEL=%USERPROFILE%\.ollama\models\blobs\sha256-%HASH%"
if defined ATE_MODEL set "MODEL=%ATE_MODEL%"
echo Verifying the EXE and the pinned model. This reads about 13 GB once.
powershell.exe -NoProfile -STA -Command "$ErrorActionPreference='Stop'; $exe=(Get-FileHash -LiteralPath '..\phase1b.exe' -Algorithm SHA256).Hash; if ($exe -ne (Get-Content -LiteralPath '..\SHA256.txt' -TotalCount 1).Split(' ')[0]) { throw 'Executable checksum mismatch. Extract a fresh copy.' }; $path=$env:MODEL; if (!(Test-Path -LiteralPath $path -PathType Leaf)) { Add-Type -AssemblyName System.Windows.Forms; $f=New-Object System.Windows.Forms.OpenFileDialog; $f.Title='Select the existing Ollama GPT-OSS 20B blob or GGUF'; if ($f.ShowDialog() -ne 'OK') { throw 'Model selection cancelled' }; $path=$f.FileName }; $hash=(Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant(); if ($hash -ne $env:HASH) { throw ('Wrong model SHA256: '+$hash) }; @(('model_sha256='+$hash),('exe_sha256='+$exe),('started_utc='+[datetime]::UtcNow.ToString('o')),('processor='+$env:PROCESSOR_IDENTIFIER),('logical_processors='+$env:NUMBER_OF_PROCESSORS),('os='+[Environment]::OSVersion.VersionString)) | Set-Content -Encoding ASCII host.txt; [IO.File]::WriteAllBytes((Join-Path $pwd 'model.tmp'),[Text.Encoding]::UTF8.GetBytes($path))"
if not "%ERRORLEVEL%"=="0" (echo File verification failed. & goto :fail)
powershell.exe -NoProfile -Command "Get-CimInstance Win32_Processor -ErrorAction SilentlyContinue | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | Format-List | Out-File -Encoding ascii -Append host.txt"
echo Verified. Benchmark progress will appear below.
..\phase1b.exe --verified 2>runtime.log
set "RC=%ERRORLEVEL%"
if exist model.tmp del model.tmp
if not "%RC%"=="0" (echo Exit code %RC%. & goto :failed_run)
findstr /x /c:"COMPLETE" SUMMARY.txt >nul || goto :failed_run
echo.
type SUMMARY.txt
echo Checking report files and creating the result ZIP...
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; Add-Content host.txt ('ended_utc='+[datetime]::UtcNow.ToString('o')); $files=@('SUMMARY.txt','host.txt','settings.txt','replay.csv','widths.csv','profile.csv','cycles.csv','generation.csv','answers.txt','inputs.txt','runtime.log'); foreach ($n in $files) { if ((Get-Item -LiteralPath $n).Length -eq 0 -and $n -ne 'runtime.log') { throw ('Empty report: '+$n) } }; if ((Import-Csv replay.csv).Count -ne 600 -or (Import-Csv widths.csv).Count -ne 10 -or (Import-Csv profile.csv).Count -ne 50 -or (Import-Csv generation.csv).Count -lt 30) { throw 'Unexpected number of benchmark rows' }; Add-Type -AssemblyName System.IO.Compression.FileSystem; $zip='..\'+$env:RUN+'-RESULTS.zip'; Compress-Archive -LiteralPath $files -DestinationPath $zip; $z=[IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $zip).Path); try { foreach ($n in $files) { $item=$z.GetEntry($n); if (!$item -or $item.Length -ne (Get-Item -LiteralPath $n).Length) { throw ('Missing or incomplete result: '+$n) } } } finally { $z.Dispose() }"
if not "%ERRORLEVEL%"=="0" (echo Report check failed. Send the %RUN% folder. & goto :fail)
echo.
echo Done. Send back %RUN%-RESULTS.zip next to this launcher.
popd
pause
exit /b 0
:failed_run
echo Benchmark stopped. Send runtime.log and any partial files in %RUN%.
if exist runtime.log powershell.exe -NoProfile -Command "Get-Content -Tail 10 runtime.log"
:fail
popd
pause
exit /b 1
