@echo off
cd /d "%~dp0"
echo Starte 1B Sub-1-Bit Studio Web-UI auf http://127.0.0.1:7860 ...
python scripts\web_ui.py --checkpoint checkpoints\1b_40k_packed_bf16.safetensors --open
pause
