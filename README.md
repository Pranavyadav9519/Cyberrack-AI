# ao1jchdbc — Minimal AI model

This repository contains a minimal, runnable AI model named `ao1jchdbc`.

Quick start (Windows PowerShell):

1. Create and activate a virtual environment (optional):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
```

2. Install requirements:

```powershell
pip install -r requirements.txt
```

3. Train (synthetic data):

```powershell
D:/Python3.13/python.exe -m src.ao1jchdbc.train --epochs 10
```

4. Inference:

```powershell
D:/Python3.13/python.exe -m src.ao1jchdbc.infer --checkpoint models/ao1jchdbc.pth
```
