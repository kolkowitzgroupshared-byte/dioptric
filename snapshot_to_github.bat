@echo off
REM ==========================================================================
REM snapshot_to_github.bat -- monthly snapshot of this PC's dioptric code
REM
REM New file, written by Claude (Anthropic) on 2026-12-06 at the user's
REM request. Double-click it (or run it from a terminal) once a month.
REM For Windows Task Scheduler, run it as: snapshot_to_github.bat /auto
REM (same steps, but no keypress needed at the end).
REM
REM What it does, in this folder:
REM   1. checks that this PC is on branch master. The data manager names the
REM      data folders after the branch (pc_cryo\branch_master\...), so the
REM      PC should stay on master.
REM   2. git add -A           stage every change. .gitignore decides what is
REM                           left out (data_manager\, __pycache__\, ...).
REM   3. git commit           message "cryo PC snapshot YYYY-MM-DD". Stops
REM                           here if nothing changed since the last snapshot.
REM   4. git tag              cryo-YYYY-MM, or cryo-YYYY-MM-DD if that month
REM                           already has a snapshot.
REM   5. git push origin master:cryo-pc
REM                           GitHub branch cryo-pc gets the snapshot. This PC
REM                           stays on master.
REM   6. git push origin TAG  the tag from step 4.
REM It never pulls, merges or force-pushes, and never touches the lab's master
REM branch on GitHub. If a step fails it stops and says so.
REM ==========================================================================
setlocal
cd /d "%~dp0"

for /f "delims=" %%b in ('git rev-parse --abbrev-ref HEAD') do set "BRANCH=%%b"
if /i not "%BRANCH%"=="master" (
    echo This PC is on branch "%BRANCH%", not master. Nothing was done.
    goto end
)

for /f "delims=" %%d in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd"') do set "TODAY=%%d"
set "MONTH=%TODAY:~0,7%"

echo.
echo === Changes since the last snapshot ===
git status --short
echo.

git add -A
if errorlevel 1 goto fail

git diff --cached --quiet
if not errorlevel 1 (
    echo Nothing changed since the last snapshot. Nothing was done.
    goto end
)

git commit -m "cryo PC snapshot %TODAY%"
if errorlevel 1 goto fail

set "TAG=cryo-%MONTH%"
git rev-parse -q --verify "refs/tags/%TAG%" >nul 2>&1
if not errorlevel 1 set "TAG=cryo-%TODAY%"
git tag "%TAG%"
if errorlevel 1 goto fail

git push origin master:cryo-pc
if errorlevel 1 goto fail
git push origin "%TAG%"
if errorlevel 1 goto fail

echo.
echo === Done: snapshot %TAG% is on GitHub ===
echo https://github.com/kolkowitzgroupshared-byte/dioptric/tree/cryo-pc
goto end

:fail
echo.
echo *** A git step failed: see the message above. Nothing was force-pushed. ***

:end
echo.
if /i not "%~1"=="/auto" pause
endlocal
