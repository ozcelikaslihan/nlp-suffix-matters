@echo off
chcp 65001 >nul
ollama pull gemma3:4b
if not exist .venv python -m venv .venv
call .venv\Scripts\activate
pip install -r requirements.txt
python 01_prepare_data.py
python 02_run_translation.py
python 02_run_translation.py --seeds 43 44
python 03_evaluate.py
python 04_find_disagreements.py
echo DONE - results klasorune bak
pause
