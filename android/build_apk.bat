@echo off
setlocal

echo ===================================================
echo Building Currency Assistant Android APK
echo ===================================================

set "ANDROID_HOME=C:\Users\HP\AppData\Local\Android\Sdk"
set "JAVA_HOME=C:\Program Files\Android\Android Studio\jbr"
set "PATH=%JAVA_HOME%\bin;%PATH%"

set "GRADLE_BIN=C:\Users\HP\.gradle\wrapper\dists\gradle-9.3.0-bin\79n14ral3mx1ozqr3csh2u872\gradle-9.3.0\bin\gradle.bat"

if not exist "%GRADLE_BIN%" (
    echo Gradle binary not found at %GRADLE_BIN%
    pause
    exit /b 1
)

cd /d "%~dp0"
call "%GRADLE_BIN%" assembleDebug --no-daemon

if %ERRORLEVEL% equ 0 (
    echo.
    echo ===================================================
    echo APK BUILT SUCCESSFULLY!
    echo Location: %~dp0app\build\outputs\apk\debug\app-debug.apk
    echo ===================================================
) else (
    echo.
    echo Build failed with error code %ERRORLEVEL%.
)

endlocal
