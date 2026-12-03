@echo off
rem Sets up the Python environment for the Learning-to-Degrade project (Windows, NVIDIA GPU).
rem Put this file in your project folder (e.g. C:\Users\prasi\learning-to-degrade) and double-click it,
rem or run it from a Command Prompt in that folder. It takes about 10-20 minutes.
setlocal
cd /d "%~dp0"

echo === Creating virtual environment in %CD%\.venv ===
python -m venv .venv || goto :fail
call .venv\Scripts\activate.bat || goto :fail
python -m pip install --upgrade pip || goto :fail

echo.
echo === Installing PyTorch (CUDA 12.6 build, works with RTX 30-series) ===
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 || goto :fail

echo.
echo === Installing the other packages ===
pip install timm opencv-python numpy pandas scipy scikit-learn statsmodels matplotlib tqdm torchmetrics torch-fidelity gradio albumentations pillow requests || goto :fail
rem facenet-pytorch pins an older torch, so install it without its dependencies
pip install facenet-pytorch --no-deps || goto :fail

echo.
echo === Check ===
python -c "import torch, cv2, timm, facenet_pytorch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')" || goto :fail

echo.
echo DONE. In a new Command Prompt, activate the environment with:  .venv\Scripts\activate.bat
pause
exit /b 0

:fail
echo.
echo *** Something failed. Scroll up, copy the last error lines and send them to me. ***
pause
exit /b 1
