from pathlib import Path
import mlflow

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def init_mlflow():
    mlflow.set_tracking_uri("http://127.0.0.1:5000")

init_mlflow()