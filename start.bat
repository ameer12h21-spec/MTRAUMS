@echo off
setlocal EnableExtensions EnableDelayedExpansion
title MTRAUMS 2.0
cd /d "%~dp0"

rem ---------------------------------------------------------------------------
rem Starts the kiosk. On a fresh laptop it first asks whether this machine can run the
rem system at all, and only then installs what is missing - from wheels\ with no
rem internet, or from PyPI, retrying a dropped download until it finishes instead of
rem asking you to run it again. The kiosk starts only once every dependency has been
rem installed and verified by scripts\check_setup.py.
rem
rem   start.bat                     normal run
rem   CHECK_ONLY=1 start.bat        install and verify, then stop; no server started
rem   OFFLINE=1 start.bat           install from wheels\ only, never touch the network
rem   set PORT=8080 && start.bat    listen somewhere else
rem   VENV=myenv start.bat          use a different environment folder
rem   PIP_PROXY=10.0.0.1:8080       a laptop that needs a proxy to reach the internet
rem   MAX_TRIES=5 MAX_ROUNDS=2      how hard to push a flaky connection (rounds 0 = forever)
rem   help start.bat                print this list and stop
rem ---------------------------------------------------------------------------

if not defined PORT set "PORT=8000"
if not defined HOST set "HOST=127.0.0.1"
if not defined VENV set "VENV=.venv"
rem "set CHECK_ONLY=1 && start.bat" keeps the space before the && inside the value, so
rem take spaces out before comparing - otherwise the switch looks like it was never set.
if defined CHECK_ONLY set "CHECK_ONLY=%CHECK_ONLY: =%"
if defined OFFLINE set "OFFLINE=%OFFLINE: =%"
rem The same space problem applies to the two counters, and set /a compares them exactly.
if defined MAX_TRIES set "MAX_TRIES=%MAX_TRIES: =%"
if defined MAX_ROUNDS set "MAX_ROUNDS=%MAX_ROUNDS: =%"
set "PY=%VENV%\Scripts\python.exe"
set "URL=http://%HOST%:%PORT%"
set "LOGDIR=data\logs"
set "LOGFILE=%LOGDIR%\setup.log"
set "WHEELS=wheels"
if not defined MAX_TRIES set "MAX_TRIES=3"
rem Rounds are unlimited unless told otherwise: a college line that drops every few
rem minutes still installs everything if this window simply goes back for more.
if not defined MAX_ROUNDS set "MAX_ROUNDS=0"
set "TRIES=0"
set "ROUNDS=0"
set "BROKEN=0"
set "PIP_FLAGS=--retries 10 --timeout 180"
if defined PIP_PROXY set "PIP_FLAGS=%PIP_FLAGS% --proxy %PIP_PROXY%"
if not exist "%LOGDIR%" mkdir "%LOGDIR%" 2>nul
if not "%~1"=="" goto :usage

echo(
echo   ==========================================================
echo    MTRAUMS 2.0  -  ATTENDANCE AND UNIFORM MANAGEMENT SYSTEM
echo    Offline kiosk  ^|  YuNet + ArcFace + YOLO11
echo   ==========================================================
echo(

rem ----------------------------------------------------------- 1 / 6  python
echo   [1/6] Python environment
if exist "%PY%" goto :python_ready
call :make_venv
:python_ready
for /f "tokens=2 delims= " %%V in ('"%PY%" -V 2^>^&1') do echo         Python %%V  (%VENV%)
echo(

rem -------------------------------------------------- 2 / 6  machine suitability
echo   [2/6] Can this laptop run it
"%PY%" scripts\check_machine_spec.py
if errorlevel 4 goto :spec_check_failed
if errorlevel 3 goto :machine_too_slow
echo(

rem ------------------------------------------------------- 3 / 6  dependencies
echo   [3/6] Dependencies
"%PY%" -m pip --version >nul 2>nul
if not errorlevel 1 goto :deps_check
echo         This environment has no pip - it was cut off while being created.
"%PY%" -m ensurepip --upgrade >nul 2>nul
"%PY%" -m pip --version >nul 2>nul
if not errorlevel 1 goto :deps_check
echo         Rebuilding %VENV% is the only way past this.
choice /C YN /T 60 /D N /M "Delete and recreate %VENV% (your records and models are kept)"
if errorlevel 2 goto :pause_exit
rmdir /s /q "%VENV%" 2>nul
call :make_venv

:deps_check
"%PY%" scripts\check_setup.py --deps --json >nul 2>nul
if not errorlevel 1 goto :deps_present
echo         Some packages are missing. The first run installs about 700 MB and
echo         takes a few minutes; every line is written to %LOGFILE%.
if not exist "%WHEELS%\*.whl" goto :no_wheels_here
echo         Found %WHEELS%\ - trying that first, it needs no internet.
set "OFFLINE_FIRST=1"
:no_wheels_here
if "%OFFLINE%"=="1" echo         OFFLINE=1 so only %WHEELS%\ is used.
if not "%OFFLINE%"=="1" if not defined OFFLINE_FIRST (
    echo         No internet on this laptop? Run scripts\fetch_wheels.py on one that
    echo         has it and copy the wheels folder next to the project.
)
echo(
goto :install

rem ------------------------------------------------------- install, retry, verify
:install
set /a TRIES+=1
set "PIP_OK=0"
if not "%OFFLINE_FIRST%"=="1" goto :install_online
echo         Attempt !TRIES! of %MAX_TRIES% - offline, from %WHEELS%\
"%PY%" -m pip install --no-index --find-links "%WHEELS%" --log "%LOGFILE%" -r requirements.txt
if not errorlevel 1 goto :pip_done
if "%OFFLINE%"=="1" goto :wheels_incomplete
echo         Those wheels do not cover this Python version.
set "OFFLINE_FIRST=0"

:install_online
echo         Attempt !TRIES! of %MAX_TRIES% - downloading from PyPI
"%PY%" -m pip install %PIP_FLAGS% --log "%LOGFILE%" -r requirements.txt
if not errorlevel 1 goto :pip_done
rem     A slow line can deliver every package and still exit on a warning. The imports
rem     are the real answer, so they are checked before this attempt counts as a failure.
"%PY%" scripts\check_setup.py --deps --json >nul 2>nul
if not errorlevel 1 goto :pip_done
echo(
echo         That attempt did not finish. Packages already downloaded stay in the pip
echo         cache, so the next one continues instead of starting over.
if !TRIES! LSS %MAX_TRIES% goto :short_break
goto :long_break

:pip_done
set "PIP_OK=1"
"%PY%" scripts\check_setup.py --deps --json >nul 2>nul
if not errorlevel 1 goto :deps_ready
set /a BROKEN+=1
if !BROKEN! GEQ 2 goto :broken_install
echo(
echo         pip reported success, but these packages still cannot be imported:
"%PY%" scripts\check_setup.py --deps
echo(
echo         A half-installed package is fetched again, so this is worth one more round.
goto :install

rem ------------------------------------------------------- the retry ladder
:short_break
set /a "WAIT=8*TRIES"
if %WAIT% GTR 60 set "WAIT=60"
echo         Going again in %WAIT% seconds - you do not need to restart this.
"%PY%" -c "import time;time.sleep(%WAIT%)"
goto :install

:long_break
set /a ROUNDS+=1
echo(
if not "%MAX_ROUNDS%"=="0" if !ROUNDS! GEQ %MAX_ROUNDS% goto :no_internet
if !ROUNDS! EQU 2 if exist "%WHEELS%\*.whl" if not "%OFFLINE_FIRST%"=="1" (
    echo         Two rounds without the internet working. The wheels folder is here, so
    echo         the next round installs from %WHEELS%\ instead of downloading.
    set "OFFLINE_FIRST=1"
)
echo         Round !ROUNDS! - this window keeps going by itself, so leave it open.
echo         Press Ctrl+C only if you would rather stop.
set /a "WAIT=20*ROUNDS"
if %WAIT% GTR 120 set "WAIT=120"
"%PY%" -c "import time;time.sleep(%WAIT%)"
set "TRIES=0"
goto :install

:deps_ready
for /f "delims=" %%P in ('"%PY%" -m pip --version 2^>^&1') do echo         %%P
echo(
goto :models

:deps_present
echo         All present - no download needed.
echo(

rem --------------------------------------------------------- 4 / 6  model weights
:models
echo   [4/6] Model weights
"%PY%" scripts\download_models.py
if errorlevel 1 goto :models_failed
echo(

rem The uniform model loads through the Microsoft C++ runtime, which a clean laptop often
rem never had installed. This copies those DLLs next to the interpreter this setup just
rem made, when Windows has them at all. Nothing to copy is a caution, not a failure.
"%PY%" scripts\fix_msvc_runtime.py

rem ------------------------------------------------------------- 5 / 6  full report
echo   [5/6] Setup report
"%PY%" scripts\check_setup.py
if errorlevel 1 goto :incomplete
echo(

if "%CHECK_ONLY%"=="1" goto :check_only_done

rem ---------------------------------------------------------------- 6 / 6  kiosk
echo   [6/6] Kiosk
netstat -ano | findstr /r /c:":%PORT% .*LISTENING" >nul 2>nul
if not errorlevel 1 (
    echo         Port %PORT% is already in use.
    echo         Close the other instance, or start this one on another port:
    echo             set PORT=8080 ^&^& start.bat
    goto :pause_exit
)

if not exist "data\databases\initial-admin-password.txt" goto :launch
echo         Administrator sign-in details: data\databases\initial-admin-password.txt
echo(

:launch
echo         %URL%   (keep this window open - closing it stops the kiosk)
echo(
start "" /b "%PY%" -c "import time,webbrowser;time.sleep(3);webbrowser.open('%URL%')"
"%PY%" -m uvicorn app.main:app --host %HOST% --port %PORT%
if not errorlevel 1 goto :stopped
set "SERVER_RC=%ERRORLEVEL%"
echo(
echo   [FAIL 601] The kiosk stopped on its own with exit code %SERVER_RC%.
echo            Read the lines above - a missing weight or a blocked port is
echo            almost always the cause.
goto :pause_exit

:stopped
echo(
echo         Kiosk stopped.
goto :finish

rem -------------------------------------------------------------- failure routes
:no_python
echo(
echo   [FAIL 101] Python 3.11 to 3.14 was not found on this laptop.
echo            Install it from https://www.python.org/downloads/windows/ and tick
echo            "Add python.exe to PATH" during setup, then run start.bat again.
echo            If the Microsoft Store opens when you type python, install from
echo            python.org and turn off "App execution aliases" in Settings.
goto :pause_exit

:venv_failed
echo(
echo   [FAIL 102] Could not create the %VENV% virtual environment.
echo            The project folder must be writable and Python must include venv.
echo            From a command prompt in this folder try:  python -m venv %VENV%
goto :pause_exit

:machine_too_slow
echo(
echo   [FAIL 201] This laptop is below the minimum specification for the kiosk.
echo            It would install, but recognition could take several seconds per
echo            student and the morning queue would back up. The reasons are above.
echo            README.md, "Which machines this runs on", lists what is needed.
goto :pause_exit

:spec_check_failed
echo(
echo   [FAIL 202] The machine check could not read this copy of Windows.
echo            Continuing anyway - installing is still safe.
echo(
"%PY%" -c "import time;time.sleep(3)"
goto :deps_check

:wheels_incomplete
echo(
echo   [FAIL 303] The wheels folder does not hold everything this Python needs.
echo            Retrying cannot help - the folder is incomplete, the connection is
echo            not the problem.
echo              - make it again on a laptop that has internet:
echo                    scripts\fetch_wheels.py
echo                add --python-version X.Y if this laptop runs a different Python
echo              - or drop OFFLINE=1 and start.bat will use the internet instead.
echo            Detail: %LOGFILE%
goto :pause_exit

:no_internet
echo(
echo   [FAIL 302] The dependencies could not be downloaded.
echo            This launcher keeps retrying on its own, so reaching this line means
echo            %MAX_ROUNDS% rounds finished without a working connection. Try:
echo              - plug in a connection that works and run start.bat again.
echo              - on a laptop that does have internet, run
echo                    scripts\fetch_wheels.py
echo                then copy the whole wheels folder to this project and run
echo                start.bat again - it installs from wheels with no internet at all.
echo              - behind a college proxy?  set PIP_PROXY=address:port ^&^& start.bat
echo              - leave the cap off so it never stops by itself:
echo                    set MAX_ROUNDS=0 ^&^& start.bat
echo            Full detail: %LOGFILE%
goto :pause_exit

:broken_install
echo(
echo   [FAIL 304] pip reported a finished install twice, but these packages still
echo            cannot be imported:
"%PY%" scripts\check_setup.py --deps
echo(
echo            That is a broken install, not a slow connection, so more retries
echo            cannot fix it. Usual causes:
echo              - antivirus holding a file: pause it, delete %VENV% and run
echo                start.bat again (records, models and wheels are kept).
echo              - no disk space left:  scripts\check_machine_spec.py shows it.
echo            Detail: %LOGFILE%
goto :pause_exit

:incomplete
echo(
echo   [FAIL 301] Setup is not complete - the report above shows what is missing.
echo            Packages: run start.bat again, or install from the wheels folder.
echo            Weights:  copy the models folder from a working laptop, or run
echo                      scripts\download_models.py with an internet connection.
goto :pause_exit

:models_failed
echo(
echo   [FAIL 401] Model weights are not available.
echo            The face engine needs models\face\face_detection_yunet_2023mar.onnx
echo            and models\face\face_embedding_arcface_w600k_mbf.onnx.
echo            With no internet, copy the whole models folder from a laptop where
echo            start.bat has already run once.
goto :pause_exit

:check_only_done
echo(
echo   ==========================================================
echo    SETUP COMPLETE - CHECK_ONLY=1, so the kiosk was not started.
echo    Run start.bat on its own to open it.
echo   ==========================================================
goto :pause_exit

:pause_exit
echo(
if exist "%LOGFILE%" echo   Log file: %LOGFILE%
echo(
pause
goto :finish

rem -------------------------------------------------------------------- helpers
rem Batch expands %VAR% when it reads a whole block, so anything set by a
rem subroutine has to be used one line at a time, not inside parentheses.
:make_venv
echo         No virtual environment here yet - creating one.
set "BASE_PY="
call :try_python "py -3"
if not defined BASE_PY call :try_python python
if not defined BASE_PY call :try_python python3
if not defined BASE_PY goto :no_python
echo         Using !BASE_PY!
!BASE_PY! -m venv "%VENV%"
if errorlevel 1 goto :venv_failed
if not exist "%PY%" goto :venv_failed
exit /b 0

:try_python
%~1 -V >nul 2>nul
if errorlevel 1 exit /b 0
if defined BASE_PY exit /b 0
set "BASE_PY=%~1"
exit /b 0

:usage
echo(
echo   start.bat starts the kiosk on http://%HOST%:%PORT% and sets up a fresh laptop.
echo(
echo   Use it with no argument. To change how it behaves, set a variable first:
echo(
echo     set PORT=8080              listen on another port
echo     set CHECK_ONLY=1           install and verify, then stop without a server
echo     set OFFLINE=1              install only from the wheels folder
echo     set VENV=myenv             use another environment folder
echo     set PIP_PROXY=host:port    reach PyPI through a proxy
echo     set MAX_TRIES=5            attempts before it takes a longer break
echo     set MAX_ROUNDS=2           rounds before it gives up (0 keeps going)
echo(
echo   Installing with no internet: on a laptop that has it, run
echo       .venv\Scripts\python.exe scripts\fetch_wheels.py
echo   then copy the whole wheels folder into this project.
echo(
goto :finish

:finish
endlocal
