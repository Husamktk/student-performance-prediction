# Student Performance Prediction

A machine learning project that predicts a student's final academic grade (G3) using student demographic, family, study, and social characteristics.

The project uses a trained RandomForestRegressor model and provides an interactive Streamlit web application for making predictions.

---

## Project Overview

The goal of this project is to build an end-to-end machine learning system that estimates a student's final grade based on information available before the final grade is known.

### Main Workflow

- Data inspection
- Exploratory Data Analysis (EDA)
- Data preprocessing
- Model training
- Model comparison
- Hyperparameter tuning
- Model evaluation
- Feature importance analysis
- Prediction pipeline
- Streamlit web application

---

## Objective

Predict the student's final grade:

G3 - Final Grade

The target grade is measured on a scale from 0 to 20.

---

## Leakage Prevention

The original dataset contains:

- G1 - First period grade
- G2 - Second period grade
- G3 - Final grade

G1 and G2 were intentionally excluded from the prediction model to prevent target leakage.

The final prediction model uses 30 original input features.

---

## Final Model

RandomForestRegressor

The trained model is stored at:

models/final_model.joblib

The saved pipeline contains:

- Preprocessing
- Random Forest model

This allows the same preprocessing used during training to be reused during prediction.

---

## Model Performance

| Metric | Score |
|---|---:|
| MAE | 2.007 |
| RMSE | 2.798 |
| R2 | 0.197 |

The model has an MAE of approximately 2 points, meaning predictions differ from actual grades by around 2 points on average on the evaluated test data.

The R2 score is approximately 0.197.

---

## Streamlit Application

The project includes an interactive Streamlit interface.

Users can enter information about:

### Student Profile

- School
- Sex
- Age
- Address
- Family size
- Parents' cohabitation
- Nursery attendance
- Higher education intention
- Internet access
- Romantic relationship

### Family and Support

- Mother's education
- Father's education
- Mother's job
- Father's job
- Reason for choosing school
- Guardian
- Extra educational support
- Family educational support
- Paid classes
- Extracurricular activities

### Study and Habits

- Travel time
- Study time
- Past class failures
- Family relationship quality
- Free time
- Going out with friends
- Health
- Absences

### Alcohol Consumption

- Workday alcohol use
- Weekend alcohol use

The UI converts dataset codes into understandable descriptions.

---

## Application Testing

Three different student profiles were tested successfully.

| Test | Profile | Prediction | Status |
|---|---|---:|---|
| Test 1 | More favorable profile | 13.96 / 20 | PASS |
| Test 2 | Higher-risk profile | 7.66 / 20 | PASS |
| Test 3 | Average profile | 10.45 / 20 | PASS |

The application successfully accepted different student profiles and generated predictions.

---

## Prediction Pipeline

User Input
↓
Input Validation
↓
Pandas DataFrame
↓
Saved Preprocessing Pipeline
↓
RandomForestRegressor
↓
Predicted G3
↓
Streamlit Result

The prediction layer is implemented in:

src/predict.py

---

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit
- Matplotlib
- Seaborn

---

## Run Locally

Install the required packages:

pip install -r requirements.txt

Run the Streamlit application:

streamlit run app.py

The application will normally be available at:

http://localhost:8501

---

## Project Structure

student-performance-prediction/

├── app.py
├── data/
│   └── raw/
│       └── student-por.csv
├── models/
│   ├── final_model.joblib
│   ├── final_model_metadata.json
│   └── model_metadata.json
├── reports/
│   ├── dataset_info.md
│   ├── dataset_inspection.md
│   ├── eda_summary.md
│   ├── feature_importance.csv
│   ├── final_metric_verification.md
│   ├── independent_metric_audit.md
│   ├── interpretability.md
│   ├── interpretability_summary.md
│   ├── metric_verification.md
│   ├── modeling_summary.md
│   ├── model_comparison.csv
│   ├── prediction_verification.md
│   ├── tuning_results.csv
│   └── tuning_summary.md
└── src/
    ├── preprocess.py
    └── predict.py

---

## Limitations

- The dataset is relatively small.
- The model R2 score is modest.
- The model may not generalize to different populations or educational systems.
- Feature importance does not establish causality.
- G1 and G2 are excluded intentionally to prevent leakage.
- Predictions should not be treated as definitive assessments of students.
- External validation would be required before real-world educational use.

---

## Future Improvements

- SHAP-based explainability
- Prediction uncertainty
- Better visualizations
- External dataset validation
- Model monitoring
- Cloud deployment
- Improved mobile responsiveness
- Additional machine learning models

---

## Author

Husam Ul Haq

BS Computer Science

Interests:

- Machine Learning
- Artificial Intelligence
- Python
- Data Science
- Generative AI

---

## Project Status

Completed - Portfolio Ready

The machine learning pipeline, model verification, prediction layer, interpretability analysis, Streamlit application, and application testing have been completed.

---

## Disclaimer

This project is intended for educational, demonstration, and portfolio purposes.

Predictions generated by this system should not be used as the sole basis for evaluating individual students.