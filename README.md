# Netflix Customer Churn Classification

End-to-end ML project for classifying customer churn on synthetic Netflix data. Tunes and trains an XGBoost model, logs models and their performances to MLflow, allows inference through a FastAPI endpoint (with the Gradio UI integrated) and deploys the model on AWS Fargate.

Before using the app locally or in the cloud, ensure to have run the training pipeline in order to have a fresh model instance.

## Architecture

- **Training** is local. MLflow tracks every run (params, metrics, model artifacts) in `mlflow.db` + `mlruns/`.
- After each run the pipeline writes the trained model to `src/service/models/model.pkl` directly.
- **Serving** is fully decoupled from MLflow. The app loads `model.pkl` at startup via joblib.
- **CI/CD** runs tests on every push and rebuilds the Docker image on merge to main.

## Project Structure

* [src/data](src/data/) Loads the [Kaggle dataset](https://www.kaggle.com/datasets/abdulwadood11220/netflix-customer-churn-dataset), validates its schema and applies preprocessing.
* [src/features](src/features/) Engineers features for successful churn classification.
* [src/model](src/model/) Scripts for tuning the model's hyperparameters via Optuna, training the model and evaluating its performance on accuracy, precision, recall and F1-score.
* [src/pipeline](src/pipeline/) Runs the entire pipeline. Orchestrates everything by picking up functions from the other modules.
* [src/service](src/service/) Stores the currently best model and builds its inference capability.
* [src/app](src/app/) Exposes the model as a FastAPI app with a Gradio UI for quick and user-friendly inference.

## Local Setup

```bash
uv sync
```

Run the app locally:

```bash
uv run uvicorn src.app.main:app --host 0.0.0.0 --port 8000 --reload
```

- API docs: http://localhost:8000/docs
- Gradio UI: http://localhost:8000/ui

## Training Pipeline

```bash
python -m src.pipeline.run_pipeline \
  --input data/raw/netflix_customer_churn.csv \
  --target churned
```

This runs data validation, preprocessing, feature engineering, Optuna hyperparameter tuning, XGBoost training, and saves the model to `src/service/models/model.pkl`.

To inspect past runs and compare metrics:

```bash
mlflow ui
```

Open http://localhost:5000.

After retraining, commit the updated model files and push to trigger a redeployment:

```bash
git add src/service/models/
git commit -m "retrain: <description>"
git push
```

## API

**Health check**
```
GET /
```

**Predict**
```
POST /predict
Content-Type: application/json

{
  "age": 34,
  "gender": "Female",
  "subscription_type": "Premium",
  "watch_hours": 120.5,
  "last_login_days": 3,
  "region": "Europe",
  "device": "Laptop",
  "payment_method": "Credit Card",
  "number_of_profiles": 2,
  "avg_watch_time_per_day": 2.5,
  "favorite_genre": "Drama"
}
```

Response: `{"prediction": "Not likely to churn"}` or `{"prediction": "Likely to churn"}`

## CI/CD

| Workflow | Trigger | Action |
|---|---|---|
| CI (`ci.yml`) | push / PR to main | runs pytest |
| CD (`cd.yml`) | CI passes on main | builds and pushes Docker image to Docker Hub |

Required GitHub secrets: `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`.

## AWS Fargate Deployment

The app is containerized (image stored on Docker Hub) and deployable on AWS ECS Fargate behind an Application Load Balancer.

### High-Level Overview

* Push to main → GitHub Actions builds the Docker image and pushes it to Docker Hub.
* ECS service is updated to force a new deployment.
* Once ALB health checks show "healthy", traffic is routed to the new task.
* Users call POST or open the Gradio UI at /ui via the ALB DNS.

### Infrastructure overview

```
Internet  ──►  ALB (port 80)  ──►  ECS Fargate task (port 8000)
                  │                        │
              ALB SG                   ECS task SG
         inbound: HTTP 80           inbound: TCP 8000
         outbound: all TCP          outbound: all TCP
```
