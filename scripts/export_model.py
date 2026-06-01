"""Run once locally after training to export the model to artifacts/model.pkl."""
import os
import joblib
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri(f"sqlite:///{os.path.abspath('mlflow.db')}")
client = mlflow.MlflowClient()

versions = client.get_latest_versions("churn-xgboost")
if not versions:
    raise RuntimeError("No registered model 'churn-xgboost' found — run the pipeline first.")

latest = max(versions, key=lambda v: int(v.version))
print(f"Exporting churn-xgboost v{latest.version} (run_id={latest.run_id})")

model = mlflow.sklearn.load_model(f"models:/churn-xgboost/{latest.version}")
os.makedirs("artifacts", exist_ok=True)
joblib.dump(model, "artifacts/model.pkl")
print("Saved artifacts/model.pkl")
