@echo off
set HF_ENDPOINT=https://hf-mirror.com
set HF_HUB_OFFLINE=1
start ..\python_embeded\python.exe Diffusers.py --api
start ..\python_embeded\python.exe -m http.server 8189
start http://127.0.0.1:8189/Diffusers.html
