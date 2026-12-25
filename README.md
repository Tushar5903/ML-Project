# Student Exam Performance Prediction

An end-to-end Machine Learning project that predicts a student's **math score** from demographic, socioeconomic, and reading/writing exam data. The project covers exploratory data analysis, a modular training pipeline, model comparison, and a Flask web application ready for deployment on AWS Elastic Beanstalk.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Tech Stack](#tech-stack)
- [EDA Highlights](#eda-highlights)
- [Project Structure](#project-structure)
- [ML Pipeline & Architecture](#ml-pipeline--architecture)
- [Model Performance](#model-performance)
- [Web Application](#web-application)
- [Installation & Local Setup](#installation--local-setup)
- [Deployment (AWS Elastic Beanstalk)](#deployment-aws-elastic-beanstalk)
- [Roadmap](#roadmap)
- [Author & Contact](#author--contact)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Overview

This project studies how a student's performance is influenced by gender, ethnicity, parental level of education, lunch type, test preparation course, and reading/writing scores, and turns that analysis into a working prediction service.

**Problem statement:** given a student's background and their reading and writing scores, predict their `math_score` (0-100).

**What is built:**

- Exploratory Data Analysis notebook with visualizations and insights
- Modular training pipeline covering data ingestion, preprocessing, model comparison, and artifact serialization
- Seven regression models evaluated by test R², with the best one saved for inference (the committed artifact is a `LinearRegression` model)
- Flask web application with a Bootstrap form, input validation, error handling, and result display
- Pre-configured AWS Elastic Beanstalk deployment (`.ebextensions/python.config`)

## Dataset

- **Source:** [Students Performance in Exams - Kaggle](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams?datasetId=74977)
- **Location in repo:** `Notebooks/stud.csv`
- **Size:** 1,000 rows × 8 columns (5 categorical + 3 numerical)
- **Quality:** no missing values, no duplicate rows
- **Target:** `math_score`; the remaining 7 columns are input features

### Schema

| Column | Type | Values / Range | Role |
| --- | --- | --- | --- |
| `gender` | Categorical | `female`, `male` | Feature |
| `race_ethnicity` | Categorical | `group A`, `group B`, `group C`, `group D`, `group E` | Feature |
| `parental_level_of_education` | Categorical | `some high school`, `high school`, `some college`, `associate's degree`, `bachelor's degree`, `master's degree` | Feature |
| `lunch` | Categorical | `standard`, `free/reduced` | Feature |
| `test_preparation_course` | Categorical | `none`, `completed` | Feature |
| `reading_score` | Numerical | 17-100 (mean 69.2) | Feature |
| `writing_score` | Numerical | 10-100 (mean 68.1) | Feature |
| `math_score` | Numerical | 0-100 (mean 66.1, std 15.2) | **Target** |

## Tech Stack

| Layer | Tools |
| --- | --- |
| Language / Runtime | Python 3.11 |
| Data & ML | pandas, NumPy, scikit-learn, XGBoost, CatBoost, dill |
| EDA & Visualization | matplotlib, seaborn, Jupyter Notebook |
| Web Application | Flask, Jinja2, Bootstrap 5 |
| Deployment | AWS Elastic Beanstalk (`.ebextensions/python.config`) |
| Version Control | Git, GitHub |

## EDA Highlights

Verified against `Notebooks/stud.csv` and documented in `Notebooks/EDA Student performance.ipynb`:

- Male students average higher in math (68.7 vs 63.6), while female students average higher in reading (72.6 vs 65.5) and writing (72.5 vs 63.3).
- Standard lunch is associated with higher math scores (70.0) than free/reduced lunch (58.9).
- Completing the test preparation course is associated with higher math scores (69.7 vs 64.1).
- Group E has the highest average math score (73.8); group A has the lowest (61.6).
- Students whose parents hold a master's (69.7) or bachelor's (69.4) degree average higher than those with a high school education (62.1).
- Reading (r = 0.82) and writing (r = 0.80) scores are strongly correlated with `math_score`; reading and writing correlate with each other at r = 0.96.

## Project Structure

```text
ML-Project/
├── .ebextensions/
│   └── python.config              # Elastic Beanstalk WSGI entrypoint
├── artifacts/                     # Produced by the training pipeline
│   ├── model.pkl                  # Trained model (LinearRegression)
│   ├── preprocessor.pkl           # Fitted ColumnTransformer
│   ├── raw.csv                    # Copy of the full dataset
│   ├── train.csv                  # 80% training split
│   └── test.csv                   # 20% test split
├── Notebooks/
│   ├── EDA Student performance.ipynb
│   ├── Model Training.ipynb
│   └── stud.csv                   # Dataset (1000 rows x 8 columns)
├── scr/                           # Source package
│   ├── components/
│   │   ├── data_ingestion.py      # Loads data, splits, saves artifacts
│   │   ├── data_transformation.py # Builds the preprocessing pipeline
│   │   └── model_trainer.py       # Compares models, saves the best one
│   ├── pipeline/
│   │   └── predict_pipeline.py    # CustomData + PredictPipeline
│   ├── exception.py               # CustomException with file/line details
│   ├── logger.py                  # Timestamped logging setup
│   └── utils.py                   # save_object, load_object, evaluate_models
├── templates/
│   ├── index.html                 # Welcome page
│   └── home.html                  # Prediction form and result view
├── app.py                         # Local Flask entrypoint
├── application.py                 # WSGI entrypoint for Elastic Beanstalk
├── setup.py                       # Package metadata
├── requirments.txt                # Dependency list
├── .gitignore
└── README.md
```

## ML Pipeline & Architecture

```mermaid
flowchart LR
    A["Notebooks/stud.csv"] --> B["Data Ingestion"]
    B -->|"raw.csv, train.csv, test.csv"| C["Data Transformation"]
    C -->|"preprocessor.pkl"| D["Model Training"]
    D -->|"model.pkl"| E["Prediction Pipeline"]
    F["Flask Web App"] --> E
    E --> G["Predicted Math Score"]
```

1. **Data Ingestion** (`scr/components/data_ingestion.py:21`)
   - Reads `Notebooks/stud.csv`.
   - Saves a raw copy to `artifacts/raw.csv`.
   - Splits the data 80/20 with `train_test_split(test_size=0.2, random_state=42)` into `artifacts/train.csv` and `artifacts/test.csv`.

2. **Data Transformation** (`scr/components/data_transformation.py:21`)
   - Drops `math_score` from the feature set as the target.
   - Numerical pipeline for `reading_score` and `writing_score`: `SimpleImputer(strategy="median")` followed by `StandardScaler()`.
   - Categorical pipeline for `gender`, `race_ethnicity`, `parental_level_of_education`, `lunch`, and `test_preparation_course`: `SimpleImputer(strategy="most_frequent")`, `OneHotEncoder()`, and `StandardScaler(with_mean=False)`.
   - Combines both pipelines in a `ColumnTransformer`, fitted on the training split and applied to the test split.
   - Saves the fitted preprocessor to `artifacts/preprocessor.pkl` with `dill`.

3. **Model Training** (`scr/components/model_trainer.py:28`)
   - Evaluates seven regressors: Random Forest, Decision Tree, Gradient Boosting, Linear Regression, XGBoost, CatBoost, and AdaBoost.
   - Scores each candidate with test R² using `evaluate_models()` in `scr/utils.py`, keeping the best model (R² threshold of 0.6) and saving it to `artifacts/model.pkl`.
   - The committed `artifacts/model.pkl` contains a `sklearn.linear_model.LinearRegression` model.

4. **Prediction Pipeline** (`scr/pipeline/predict_pipeline.py:11`)
   - `CustomData` accepts the seven input fields and converts them into a one-row DataFrame.
   - `PredictPipeline.predict()` loads `artifacts/preprocessor.pkl` and `artifacts/model.pkl`, transforms the input with the same preprocessor used in training, and returns the predicted `math_score`.

### Logging & Error Handling

- `scr/logger.py` configures timestamped logging written to the `logs/` directory.
- `scr/exception.py` defines `CustomException`, which captures the script name, line number, and error message for any failure in the pipeline.
- `scr/utils.py` provides `save_object` / `load_object` (dill serialization) and `evaluate_models`.

## Model Performance

Results from `Notebooks/Model Training.ipynb` on the 80/20 split (`random_state=42`, 200 test rows):

| Model | Train R² | Test R² |
| --- | ---: | ---: |
| Ridge | 0.8743 | **0.8806** |
| Linear Regression | 0.8743 | 0.8804 |
| AdaBoost Regressor | 0.8502 | 0.8536 |
| CatBoost Regressor | 0.9589 | 0.8516 |
| Random Forest Regressor | 0.9769 | 0.8478 |
| XGBoost Regressor | 0.9955 | 0.8278 |
| Lasso | 0.8071 | 0.8253 |
| K-Neighbors Regressor | 0.8552 | 0.7845 |
| Decision Tree | 0.9997 | 0.7511 |

- The notebook reports a Linear Regression accuracy of **88.04%**.
- The production training script (`scr/components/model_trainer.py`) compares its seven configured models (Ridge, Lasso, and K-Neighbors are notebook-only experiments) and saves the highest-scoring one. The committed artifact is `LinearRegression`, with a test R² of about 0.88.

## Web Application

The Flask app (`app.py` for local development, `application.py` for WSGI deployment) serves the prediction UI.

### Routes

| Method | Route | Description |
| --- | --- | --- |
| `GET` | `/` | Welcome page (`templates/index.html`) |
| `GET` | `/predict` | Prediction form (`templates/home.html`) |
| `POST` | `/predict` | Validates input, runs the prediction pipeline, and re-renders the form with the predicted score, previously entered values, and any error message |

### Form Inputs

| Field | Input | Options / Range |
| --- | --- | --- |
| Gender | Select | `male`, `female` |
| Race or Ethnicity | Select | `group A` to `group E` |
| Parental Level of Education | Select | `associate's degree`, `bachelor's degree`, `high school`, `master's degree`, `some college`, `some high school` |
| Lunch Type | Select | `free/reduced`, `standard` |
| Test Preparation Course | Select | `none`, `completed` |
| Reading Score | Number | 0-100 |
| Writing Score | Number | 0-100 |

On submit, the form values are converted to integers, passed to `CustomData` and `PredictPipeline`, and the predicted math score is displayed under **Prediction Result**. Submitted values are preserved after prediction, and a **Reset Form** button clears the fields and result. Invalid numeric input shows "Please enter valid numerical scores."; any other failure shows "Prediction failed. Please check the server logs."

## Installation & Local Setup

### Prerequisites

- Python 3.11+
- pip
- Git

### Steps

1. Clone the repository:

   ```bash
   git clone https://github.com/Tushar5903/ML-Project.git
   cd ML-Project
   ```

2. Create and activate a virtual environment.

   Windows (PowerShell):

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

   macOS / Linux:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirments.txt
   ```

4. (Optional) Retrain the model and regenerate the artifacts:

   ```bash
   python -m scr.components.data_ingestion
   ```

   This runs ingestion, transformation, and training, overwriting the files in `artifacts/`. The repository already includes trained artifacts, so this step can be skipped.

5. Start the Flask app:

   ```bash
   python app.py
   ```

6. Open the prediction form at [http://127.0.0.1:5000/predict](http://127.0.0.1:5000/predict).

## Deployment (AWS Elastic Beanstalk)

The repository is pre-configured for [AWS Elastic Beanstalk](https://aws.amazon.com/elasticbeanstalk/):

- `.ebextensions/python.config` sets `WSGIPath: application:application`.
- `application.py` exposes the Flask app instance as `application`.

Before deploying, make sure:

- The dependencies file is named `requirements.txt` (Elastic Beanstalk installs this exact filename automatically). Rename or copy the current `requirments.txt` before deploying.
- The `artifacts/` directory (trained `model.pkl` and `preprocessor.pkl`) is included in the deployment bundle.

Deployment steps using the Elastic Beanstalk CLI (AWS account and credentials required):

```bash
pip install awsebcli
eb init -p python-3.11 <app-name> --region <region>
eb create <environment-name>
eb deploy
eb open
```

## Roadmap

- Wire the hyperparameter grids defined in `scr/components/model_trainer.py` into an actual search (`GridSearchCV` / `RandomizedSearchCV`); models are currently evaluated with default estimators.
- Extend the target to `reading_score` and `writing_score`.
- Add model explainability (e.g., SHAP) and a richer result view in the UI.
- Add unit and integration tests with a CI workflow.
- Pin dependency versions and provide a `Dockerfile`.
- Standardize naming: `scr` to `src`, `requirments.txt` to `requirements.txt`.

## Author & Contact

**Tushar**

- GitHub: [Tushar5903](https://github.com/Tushar5903)
- Email: [tusharkumar0509@gmail.com](mailto:tusharkumar0509@gmail.com)
- Repository: [Tushar5903/ML-Project](https://github.com/Tushar5903/ML-Project)

## Acknowledgements

- [Students Performance in Exams](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams?datasetId=74977) dataset on Kaggle
- Built with scikit-learn, XGBoost, CatBoost, Flask, Bootstrap, pandas, NumPy, matplotlib, and seaborn

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

Copyright (c) 2026 Tushar
