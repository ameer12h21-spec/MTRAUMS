@echo off
setlocal EnableExtensions EnableDelayedExpansion
title MTRAUMS - Test Suite
cd /d "%~dp0"

set "VENV=.venv"
set "PY=%VENV%\Scripts\python.exe"

echo(
echo   ==========================================================
echo    MTRAUMS 2.0  -  VERIFICATION
echo    unit tests  ^|  real-model end-to-end  ^|  setup report
echo   ==========================================================
echo(

rem ------------------------------------------------------------ 1 / 4 python
echo   [1/4] Python environment
if not exist "%PY%" (
    echo         No virtual environment found.
    echo         Run start.bat once first - it installs the dependencies.
    goto :pause_exit
)
for /f "tokens=2 delims= " %%V in ('"%PY%" -V') do echo         Python %%V  (%VENV%)
echo(

rem ---------------------------------------------------------- 2 / 4 unit tests
echo   [2/4] Unit tests  (isolated temporary database, fake engines)
"%PY%" -m pytest -q
if errorlevel 1 goto :unit_failed
echo(

rem ------------------------------------------------------------ 3 / 4 models
echo   [3/4] Model weights
"%PY%" scripts\download_models.py
if errorlevel 1 goto :models_failed
echo(

rem ----------------------------------------------------------- 4 / 4 real run
echo   [4/4] End-to-end run with the real YuNet, ArcFace and YOLO engines
echo         (first call loads the weights, so allow up to a minute)
"%PY%" scripts\smoke_test.py
if errorlevel 1 goto :smoke_failed
echo(

echo   ==========================================================
echo    ALL CHECKS PASSED
echo    Start the kiosk with:  start.bat
echo   ==========================================================
goto :end

rem ----------------------------------------------------------- failure routes
:unit_failed
echo(
echo   [FAIL 201] Unit tests failed.
echo            Scroll up for the failing test names. If you changed code,
echo            the report shows exactly which behaviour broke.
goto :pause_exit

:models_failed
echo(
echo   [FAIL 202] Model download failed.
echo            The end-to-end run needs models\face\face_detection_yunet_2023mar.onnx,
echo            models\face\face_embedding_arcface_w600k_mbf.onnx and
echo            models\uniform\uniform_best.pt. Retry with internet access, or copy
echo            the files in by hand.
goto :pause_exit

:smoke_failed
echo(
echo   [FAIL 203] The end-to-end run failed with the real engines.
echo            Check the setup report above: usually a missing weight,
echo            a blocked port, or an old database that needs repair.
goto :pause_exit

:pause_exit
echo(
pause

:end
endlocal
