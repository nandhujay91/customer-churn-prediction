# Customer Churn Prediction with Cost-Based Decision Optimisation

**End-to-End Machine Learning Engineering | Python | Scikit-learn | XGBoost | FastAPI | MLflow | Docker**

## 1. Project Overview

Customer churn is a major challenge for telecom companies. Identifying customers who are likely to leave helps businesses take proactive steps to improve customer retention.

This project demonstrates an end-to-end machine learning pipeline that:

- Predicts whether a telecom customer is likely to churn.
- Generates churn probabilities for individual customers.
- Compares Logistic Regression and XGBoost models.
- Selects decision thresholds based on estimated business costs.
- Tracks experiments and model performance using MLflow.
- Validates incoming customer data before prediction.
- Monitors changes in incoming data.
- Serves predictions through a FastAPI application.
- Packages the application using Docker.

**The objective:** build a practical machine learning solution that connects customer churn predictions with business retention decisions.

## 2. Business Problem

Customer churn directly affects telecom revenue and long-term customer relationships.

Businesses face three important challenges:

1. **Customer retention:** identifying customers who are likely to leave before they cancel their service.
2. **Prediction trade-offs:** missing a potential churner can be more expensive than sending an unnecessary retention offer.
3. **Changing customer behaviour:** customer characteristics and service preferences can change over time, potentially affecting model performance.

A useful churn prediction system should therefore do more than classify customers. It should help businesses prioritise retention actions based on estimated business costs.

## 3. Solution Architecture

The project follows this workflow:

```text
              IBM Telco Customer Dataset
                         |
                         v
                 Data Ingestion
                         |
                         v
                 Data Cleaning
                         |
                         v
                Data Validation
                         |
                         v
                Feature Engineering
                         |
                         v
                  Model Training
                         |
             +-----------+-----------+
             |                       |
             v                       v
      Logistic Regression          XGBoost
             |                       |
             +-----------+-----------+
                         |
                         v
                 Model Evaluation
                         |
                         v
              Cost-Based Threshold
                    Selection
                         |
                         v
                 MLflow Tracking
                         |
                         v
                  Trained Model
                         |
                         v
                  FastAPI Service
                         |
                         v
               Customer Churn Prediction
                         |
                         v
                  Data Drift Check
```

**Supporting infrastructure:**

- MLflow tracks model experiments, parameters and evaluation metrics.
- FastAPI provides an interface for customer churn predictions.
- Docker packages the application for consistent execution.
- GitHub Actions automates testing and code quality checks.

## 4. Dataset

**Dataset:** IBM Telco Customer Churn dataset.

**Source:** [Kaggle – Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

| Description | Value |
|---|---:|
| Total customers | 7,043 |
| Features | 19 |
| Target variable | Churn |
| Problem type | Binary classification |
| Churn rate | Approximately 27% |
| Non-churn rate | Approximately 73% |

The dataset contains customer information such as:

- Contract type.
- Customer tenure.
- Monthly charges.
- Total charges.
- Internet service.
- Payment method.
- Customer churn status.

### Data preparation

- Checked missing values and data quality.
- Converted `TotalCharges` into numeric format.
- Removed customer identifiers.
- Analysed the distribution of churn and non-churn customers.
- Encoded categorical variables.
- Standardised numerical features.
- Prepared training and testing datasets.

## 5. Machine Learning

Two classification algorithms were trained and compared:

- Logistic Regression.
- XGBoost.

Class weighting was used to address the imbalance between churn and non-churn customers.

### Business-cost-based threshold optimisation

Instead of relying only on the default classification threshold of 0.50, I implemented a cost-based threshold selection approach.

The approach considers two business costs:

- **False Negative:** a customer leaves but the model fails to identify them as likely to churn.
- **False Positive:** a customer is incorrectly identified as likely to churn, resulting in an unnecessary retention offer.

The objective is to minimise:

`Total Cost = (False Negatives × Cost of Lost Customer) + (False Positives × Cost of Retention Offer)`

Illustrative business-cost assumptions:

- Cost of a missed churner: $500.
- Cost of an unnecessary retention offer: $100.

These values are configurable and should be validated against actual business data before real-world use.

### Model evaluation results

The following results were obtained on the held-out test dataset.

| Model | Threshold | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.50 | 80.4% | 64.9% | 57.0% | 60.7% | 0.836 |
| **Logistic Regression** | **0.34** | **65.2%** | **42.8%** | **91.2%** | **58.2%** | **0.836** |
| XGBoost | 0.50 | 77.9% | 59.6% | 52.4% | 55.8% | 0.830 |

### Key findings

- Logistic Regression achieved the highest ROC-AUC among the evaluated models.
- At the default threshold of 0.50, churn recall was 57%.
- At the cost-optimised threshold of 0.34, recall increased to 91.2%.
- The higher recall came with lower precision, increasing the number of customers incorrectly flagged as likely to churn.

This demonstrates how changing a decision threshold can align model predictions with business priorities.

## 6. Backend and API

**FastAPI** provides an interface for generating customer churn predictions.

The application supports:

- Customer input validation.
- Feature preparation for new customer records.
- Churn probability prediction.
- Classification using the selected decision threshold.
- API health checks.
- Clear validation errors for invalid inputs.

The prediction pipeline uses the same feature preparation logic as the training workflow to maintain consistency between model development and inference.

## 7. Experiment Tracking and Monitoring

### MLflow experiment tracking

MLflow is used to record model training experiments and compare results across runs.

Tracked information includes:

- Model parameters.
- Selected model.
- Decision thresholds.
- Precision, recall and F1-score.
- ROC-AUC.
- Business-cost calculations.
- Trained model artifacts.

To launch the MLflow interface:

```bash
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open `http://127.0.0.1:5000` in your browser.

### Data drift monitoring

The project implements a basic statistical drift detection mechanism.

Incoming customer data is compared against the training dataset baseline using:

- Tenure.
- MonthlyCharges.
- TotalCharges.

A feature is flagged when its mean shifts by more than two standard deviations from the training baseline.

This provides an initial mechanism for identifying changes in incoming customer data.

**Current limitation:** the implementation monitors three numerical features using mean and standard deviation comparisons. It does not yet cover categorical drift or advanced methods such as PSI.

## 8. Model Deployment

### FastAPI prediction service

The trained model is exposed through a FastAPI application.

Start the API:

```bash
python -m uvicorn src.api:app --reload --port 8000
```

Access the interactive API documentation:

`http://127.0.0.1:8000/docs`

### Available endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Check API and model availability |
| `POST /predict` | Generate a customer churn probability and prediction |

Invalid customer inputs, such as unrecognised contract categories, return clear validation errors instead of causing an application crash.

## 9. Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Feature engineering | Pandas, One-Hot Encoding, StandardScaler |
| API | FastAPI, Uvicorn |
| Experiment tracking | MLflow |
| Data monitoring | Statistical drift detection |
| Deployment | Docker |
| Testing | Pytest |
| Code quality | Ruff |
| CI/CD | GitHub Actions |
| Configuration | YAML |

## 10. Running the Project

### Prerequisites

- Python
- Docker Desktop
- Git

### Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the pipeline

**Step 1 – Clean the dataset**

```bash
python src/data/make_dataset.py
```

**Step 2 – Build features**

```bash
python src/features/build_features.py
```

**Step 3 – Train and evaluate models**

```bash
python src/models/train_model.py
```

**Step 4 – Generate predictions**

```bash
python src/models/predict_model.py data/raw/new_customers.csv data/processed/predictions.csv
```

The pipeline is configured through `configs/base.yaml`. Supported command-line options can override configuration defaults, including business-cost assumptions.

## 11. Docker and Continuous Integration

### Docker deployment

The project includes a multi-stage Docker build with separate build, testing and runtime stages.

The build process includes test and lint checks before producing the final application image.

Build the image:

```bash
docker build -t churn-prediction:latest .
```

Run the container:

```bash
docker run --rm -v "${PWD}\data:/app/data" -v "${PWD}\models:/app/models" -v "${PWD}\logs:/app/logs" churn-prediction:latest
```

### Automated testing

Run the test suite:

```bash
pytest tests/ -v
```

Run code quality checks:

```bash
ruff check src/
```

GitHub Actions runs automated linting and tests whenever code is pushed to the repository.

## 12. Key Engineering Learnings

Through this project, I worked on:

- Building an end-to-end machine learning pipeline.
- Handling imbalanced classification datasets.
- Comparing Logistic Regression and XGBoost.
- Applying feature encoding and standardisation.
- Optimising decision thresholds using business costs.
- Evaluating precision, recall, F1-score and ROC-AUC.
- Tracking experiments using MLflow.
- Validating customer data before inference.
- Building a prediction API using FastAPI.
- Implementing basic data drift monitoring.
- Containerising an application using Docker.
- Automating tests and code quality checks using GitHub Actions.

## 13. Project Status and Future Improvements

The core machine learning pipeline, cost-based threshold optimisation, experiment tracking, data validation, prediction API, basic drift monitoring and Docker workflow have been implemented.

Further improvements include:

- Implementing PSI-based and categorical feature drift monitoring.
- Adding automated retraining triggers.
- Introducing model versioning and a model registry.
- Adding API authentication and access control.
- Integrating customer retention campaign data.
- Evaluating performance using new, time-based customer data.
- Improving deployment security and production monitoring.

## License

See the [LICENSE](LICENSE) file.
