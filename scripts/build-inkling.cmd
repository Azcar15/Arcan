@echo off
setlocal EnableExtensions

if not defined INKLING_ARCH set "INKLING_ARCH=gfx1100"

if not defined VCVARS call :try_vcvars "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS call :try_vcvars "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS call :try_vcvars "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS call :try_vcvars "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS call :try_vcvars "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS call :try_vcvars "C:\Program Files (x86)\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS call :try_vcvars "C:\Program Files (x86)\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS call :try_vcvars "C:\Program Files (x86)\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"

if not defined VCVARS goto no_vcvars
if not exist "%VCVARS%" goto bad_vcvars

if not defined INKLING_HIPCC if defined HIP_PATH call :resolve_hip_path "%HIP_PATH%"
if not defined INKLING_HIPCC call :try_hipcc "C:\Program Files\AMD\ROCm\6.2\bin\hipcc.bin.exe"
if not defined INKLING_HIPCC call :try_hipcc "C:\Program Files\AMD\ROCm\6.2\bin\hipcc.exe"
if not defined INKLING_HIPCC call :try_hipcc "C:\Program Files\AMD\ROCm\6.2\bin\hipcc.bat"
if not defined INKLING_HIPCC call :try_where hipcc.bin.exe
if not defined INKLING_HIPCC call :try_where hipcc.exe
if not defined INKLING_HIPCC call :try_where hipcc.bat

if not defined INKLING_HIPCC goto no_hipcc

call "%VCVARS%" >nul
if errorlevel 1 exit /b 1

pushd "%~dp0.."
if not exist build mkdir build
call "%INKLING_HIPCC%" -O3 -std=c++17 --offload-arch=%INKLING_ARCH% -x hip -shared kernels\inkling_experts.hip.cpp -o build\inkling_experts.dll
if errorlevel 1 goto failed
call "%INKLING_HIPCC%" -O3 -std=c++17 --offload-arch=%INKLING_ARCH% -x hip -shared kernels\inkling_loop_controls.hip.cpp -o build\inkling_loop_controls.dll
if errorlevel 1 goto failed
call "%INKLING_HIPCC%" -O3 -std=c++17 --offload-arch=%INKLING_ARCH% -x hip -shared kernels\inkling_decode.hip.cpp kernels\inkling_loop_controls.hip.cpp kernels\inkling_experts.hip.cpp -o build\inkling_decode.dll
if errorlevel 1 goto failed
call "%INKLING_HIPCC%" -O3 -std=c++17 --offload-arch=%INKLING_ARCH% -x hip -shared kernels\inkling_dflash2.hip.cpp -o build\inkling_dflash2.dll
if errorlevel 1 goto failed

if "%~1"=="" goto done
if not exist "%~1\include\llama.h" goto bad_llama
cl.exe /nologo /std:c++20 /EHsc /O2 /I"%~1\include" /I"%~1\ggml\include" scripts\inkling_route_trace.cpp /Fobuild\inkling_route_trace.obj /Febuild\inkling-route-trace.exe
if errorlevel 1 goto failed
cl.exe /nologo /std:c++20 /EHsc /O2 /LD /I"%~1\include" /I"%~1\ggml\include" scripts\inkling_reference.cpp /Fobuild\inkling_reference.obj /Febuild\inkling_reference.dll
if errorlevel 1 goto failed
cl.exe /nologo /std:c++20 /EHsc /O2 /DINKLING_REF_CLI /I"%~1\include" /I"%~1\ggml\include" scripts\inkling_reference.cpp /Fobuild\inkling_reference_cli.obj /Febuild\inkling-reference.exe
if errorlevel 1 goto failed
:done
popd
exit /b 0

:no_vcvars
echo Visual Studio 2022 x64 Build Tools vcvars64.bat was not found. Set VCVARS to its path.
exit /b 1

:bad_vcvars
echo Configured VCVARS does not exist: "%VCVARS%"
exit /b 1

:no_hipcc
echo AMD ROCm hipcc compiler was not found. Set HIP_PATH or INKLING_HIPCC.
exit /b 1

:bad_llama
echo Pass the root of the matching llama.cpp source archive.
:failed
popd
exit /b 1

:try_vcvars
if exist "%~1" set "VCVARS=%~1"
exit /b 0

:try_hipcc
if not defined INKLING_HIPCC if exist "%~1" set "INKLING_HIPCC=%~1"
exit /b 0

:try_where
for /f "delims=" %%P in ('where %~1 2^>nul') do if not defined INKLING_HIPCC set "INKLING_HIPCC=%%P"
exit /b 0

:resolve_hip_path
set "ARCAN_HIP_ROOT=%~1"
if "%ARCAN_HIP_ROOT:~-1%"=="\" set "ARCAN_HIP_ROOT=%ARCAN_HIP_ROOT:~0,-1%"
call :try_hipcc "%ARCAN_HIP_ROOT%\bin\hipcc.bin.exe"
call :try_hipcc "%ARCAN_HIP_ROOT%\bin\hipcc.exe"
call :try_hipcc "%ARCAN_HIP_ROOT%\bin\hipcc.bat"
exit /b 0
