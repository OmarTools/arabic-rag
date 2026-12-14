@echo off
REM Start the local Arabic RAG assistant.
cd /d "%~dp0"
if not exist "%USERPROFILE%\.arabic-rag\models\e5-small\onnx\model_quantized.onnx" (
  echo Downloading the embedding model, about 120 MB, one time...
  python -m app.setup_models
)
python -m app.server
