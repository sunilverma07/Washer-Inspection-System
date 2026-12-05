@echo off
cd /d "C:\Users\fiem_\Desktop\Washer_Vision_System"

echo ==========================================
echo       WASHER VISION SYSTEM
echo ==========================================
echo Starting system...
echo.

py run_washer_camera.py --model weights/yolov8l_640.pt

echo.
echo System stopped.
pause