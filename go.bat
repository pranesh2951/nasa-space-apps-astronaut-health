@echo off
setlocal
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe

if not exist %PY% (
  echo The .venv folder was not found in this folder.
  pause
  exit /b
)

:menu
cls
echo ============================================
echo   ASTRONAUT HEALTH MONITOR - control panel
echo ============================================
echo   1  Train the model
echo   2  Test the model on test.csv
echo   3  Start the dashboard (opens the browser)
echo   4  Start the live simulator (new window)
echo   5  Build the deploy folder
echo   6  Upload the deploy folder to Hugging Face
echo   A  Automatic: 1 + 2 + 5 + 6
echo   Q  Quit
echo.
choice /c 123456AQ /n /m "Press a key: "
set K=%errorlevel%
if %K%==1 goto train
if %K%==2 goto test
if %K%==3 goto run
if %K%==4 goto sim
if %K%==5 goto deploy
if %K%==6 goto upload
if %K%==7 goto all
exit /b

:train
call :do_train
pause
goto menu

:test
call :do_test
pause
goto menu

:run
if not exist app.py (echo app.py not found & pause & goto menu)
start "Server" cmd /k %PY% app.py
start "" cmd /c "ping -n 10 127.0.0.1 >nul & start http://localhost:5000/"
goto menu

:sim
if not exist simulator.py (echo simulator.py not found & pause & goto menu)
start "Simulator" cmd /k %PY% simulator.py --auto
goto menu

:deploy
call :do_deploy
pause
goto menu

:upload
call :do_upload
pause
goto menu

:all
call :do_train
call :do_test
call :do_deploy
call :do_upload
pause
goto menu

:do_train
if exist patch.py %PY% patch.py
set DATA=case01.csv
if exist combined.csv set DATA=combined.csv
echo.
echo === Training on %DATA% ===
%PY% astro_ai.py train --file %DATA%
exit /b

:do_test
echo.
echo === Testing on test.csv ===
if not exist check_test.py (echo check_test.py not found & exit /b)
if not exist test.csv (echo test.csv not found & exit /b)
%PY% check_test.py
exit /b

:do_deploy
echo.
echo === Building the deploy folder ===
for %%F in (app.py astro_ai.py test.csv frontend\grus_dashboard.html) do if not exist %%F (echo MISSING: %%F & exit /b)
set DATA=case01.csv
if exist combined.csv set DATA=combined.csv
if exist deploy rmdir /s /q deploy
mkdir deploy
copy /y app.py deploy\ >nul
copy /y astro_ai.py deploy\ >nul
copy /y test.csv deploy\ >nul
copy /y %DATA% deploy\training.csv >nul
xcopy frontend deploy\frontend\ /e /i /y >nul
> deploy\requirements.txt echo flask
>> deploy\requirements.txt echo flask-cors
>> deploy\requirements.txt echo numpy
>> deploy\requirements.txt echo pandas
>> deploy\requirements.txt echo scikit-learn
>> deploy\requirements.txt echo joblib
>> deploy\requirements.txt echo gunicorn
> deploy\Dockerfile echo FROM python:3.12-slim
>> deploy\Dockerfile echo WORKDIR /app
>> deploy\Dockerfile echo COPY requirements.txt .
>> deploy\Dockerfile echo RUN pip install --no-cache-dir -r requirements.txt
>> deploy\Dockerfile echo COPY . .
>> deploy\Dockerfile echo RUN python astro_ai.py train --file training.csv --no-cv
>> deploy\Dockerfile echo EXPOSE 7860
>> deploy\Dockerfile echo CMD ["gunicorn", "-b", "0.0.0.0:7860", "-w", "1", "--threads", "4", "--timeout", "120", "app:app"]
> deploy\README.md echo ---
>> deploy\README.md echo title: Astronaut Health Monitor
>> deploy\README.md echo sdk: docker
>> deploy\README.md echo app_port: 7860
>> deploy\README.md echo ---
>> deploy\README.md echo.
>> deploy\README.md echo Simulated astronaut health monitoring with proactive AI alerts. Not a medical device.
echo Deploy folder is ready: deploy
exit /b

:do_upload
echo.
echo === Uploading to Hugging Face ===
if not exist deploy\Dockerfile (echo Build the deploy folder first - option 5 & exit /b)
if not exist hf_token.txt (
  echo First time only: create a token with WRITE access, paste it into hf_token.txt, save and close Notepad.
  start "" https://huggingface.co/settings/tokens
  start /wait notepad hf_token.txt
)
%PY% -c "import huggingface_hub" 2>nul
if errorlevel 1 %PY% -m pip install huggingface_hub
%PY% upload_hf.py
exit /b