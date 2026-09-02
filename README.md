# 🎓 Student Performance Prediction

<p align="center">
  <strong>End-to-End Machine Learning Application for Predicting Student Final Grades</strong>
</p>

<p align="center">
  <a href="https://student-performance-prediction-snruggg9dugmwwkrpebhde.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀%20Live%20Demo-Streamlit-red?style=for-the-badge&logo=streamlit" alt="Live Demo">
  </a>
  <a href="https://github.com/Husamktk/student-performance-prediction">
    <img src="https://img.shields.io/badge/💻%20GitHub-Repository-black?style=for-the-badge&logo=github" alt="GitHub Repository">
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?style=flat-square&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?style=flat-square&logo=scikit-learn" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/Streamlit-Web%20App-red?style=flat-square&logo=streamlit" alt="Streamlit">
  <img src="https://img.shields.io/badge/Pandas-Data%20Analysis-purple?style=flat-square&logo=pandas" alt="Pandas">
  <img src="https://img.shields.io/badge/NumPy-Computing-blue?style=flat-square&logo=numpy" alt="NumPy">
</p>

---

## 📌 Overview

**Student Performance Prediction** is an end-to-end machine learning project that predicts a student's final academic grade (`G3`) using demographic, family, study, social, and behavioral characteristics.

The project includes a complete machine learning pipeline covering **data analysis, preprocessing, model training, model comparison, hyperparameter tuning, evaluation, interpretability, prediction, and deployment**.

The trained model is integrated into an interactive **Streamlit web application** where users can enter student information and receive an estimated final grade.

### 🚀 Live Application

**Try the deployed application:**

👉 https://student-performance-prediction-snruggg9dugmwwkrpebhde.streamlit.app/

### 💻 Source Code

**GitHub Repository:**

👉 https://github.com/Husamktk/student-performance-prediction

---

## 🎯 Project Objective

The objective of this project is to predict:

**G3 — Final Grade**

The final grade is measured on a scale from **0 to 20**.

The model uses information about a student's demographic background, family environment, study habits, social activities, and other behavioral characteristics to estimate the final academic grade.

---

## 🧠 Machine Learning Approach

The project follows a complete machine learning workflow:

```text
Raw Dataset
     ↓
Data Inspection
     ↓
Exploratory Data Analysis
     ↓
Data Preprocessing
     ↓
Feature Engineering / Transformation
     ↓
Model Comparison
     ↓
Hyperparameter Tuning
     ↓
Model Evaluation
     ↓
Feature Importance Analysis
     ↓
Prediction Pipeline
     ↓
Streamlit Web Application
     ↓
Cloud Deployment
```

---

## 🔒 Target Leakage Prevention

The original dataset contains:

* `G1` — First period grade
* `G2` — Second period grade
* `G3` — Final grade

`G1` and `G2` were intentionally excluded from the prediction model because they are directly related to the target variable and could introduce **target leakage**.

Therefore, the model attempts to predict the final grade using information available independently of the student's previous period grades.

The final prediction model uses **30 original input features**.

---

## 🤖 Final Model

### RandomForestRegressor

The final trained model is saved as:

```text
models/final_model.joblib
```

The saved pipeline contains:

* Data preprocessing
* Feature transformations
* Random Forest regression model

Saving the complete pipeline ensures that the same preprocessing applied during training is reused when making predictions.

---

## 📊 Model Performance

| Metric | Score |
| ------ | ----: |
| MAE    | 2.007 |
| RMSE   | 2.798 |
| R²     | 0.197 |

### Metric Interpretation

**MAE — 2.007**

On the evaluated test data, the model's predictions differ from the actual final grades by approximately **2 grade points on average**.

**RMSE — 2.798**

RMSE gives greater weight to larger prediction errors and provides another measure of prediction accuracy.

**R² — 0.197**

The R² score indicates the proportion of variation in the target variable explained by the model on the evaluated test data.

---

## 🌐 Streamlit Web Application

The project includes an interactive Streamlit application that allows users to enter student information and generate a predicted final grade.

### Student Profile

* School
* Sex
* Age
* Address
* Family size
* Parents' cohabitation
* Nursery attendance
* Higher education intention
* Internet access
* Romantic relationship

### Family & Support

* Mother's education
* Father's education
* Mother's job
* Father's job
* Reason for choosing school
* Guardian
* Extra educational support
* Family educational support
* Paid classes
* Extracurricular activities

### Study & Habits

* Travel time
* Study time
* Past class failures
* Family relationship quality
* Free time
* Going out with friends
* Health
* Absences

### Alcohol Consumption

* Workday alcohol consumption
* Weekend alcohol consumption

The application converts dataset codes into understandable descriptions to make the interface easier to use.

---

## 🖥️ Application Screenshots

### Student Performance Prediction Interface

![Student Performance Prediction](screenshots/app-home.png)

### Student Input Form

![Student Input Form](screenshots/student-inputs.png)

### Prediction Result

![Prediction Result](screenshots/prediction-result.png)

---

## 🧪 Application Testing

Three different student profiles were tested through the application.

| Test   | Profile                | Prediction | Status |
| ------ | ---------------------- | ---------: | ------ |
| Test 1 | More favorable profile | 13.96 / 20 | ✅ PASS |
| Test 2 | Higher-risk profile    |  7.66 / 20 | ✅ PASS |
| Test 3 | Average profile        | 10.45 / 20 | ✅ PASS |

The application successfully accepted different student profiles and generated predictions.

---

## 🔄 Prediction Pipeline

The prediction process follows this workflow:

```text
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
```

The prediction functionality is implemented in:

```text
src/predict.py
```

---

## 🛠️ Technologies Used

| Technology            | Purpose                             |
| --------------------- | ----------------------------------- |
| Python                | Core programming language           |
| Pandas                | Data manipulation and analysis      |
| NumPy                 | Numerical computing                 |
| Scikit-learn          | Machine learning                    |
| RandomForestRegressor | Final prediction model              |
| Joblib                | Model serialization                 |
| Matplotlib            | Data visualization                  |
| Seaborn               | Statistical visualization           |
| Streamlit             | Interactive web application         |
| Git & GitHub          | Version control and project hosting |

---

## 📁 Project Structure

```text
student-performance-prediction/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── raw/
│       └── student-por.csv
│
├── models/
│   ├── final_model.joblib
│   └── final_model_metadata.json
│
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_model_training.ipynb
│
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
│   ├── model_comparison.csv
│   ├── modeling_summary.md
│   ├── prediction_verification.md
│   ├── tuning_results.csv
│   ├── tuning_summary.md
│   └── figures/
│
├── screenshots/
│   ├── app-home.png
│   ├── student-inputs.png
│   └── prediction-result.png
│
├── src/
│   ├── preprocess.py
│   ├── predict.py
│   ├── train.py
│   ├── evaluate.py
│   ├── tune.py
│   ├── interpretability.py
│   └── independent_metric_audit.py
│
└── tests/
    └── test_tuning_metrics.py
```

---

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Husamktk/student-performance-prediction.git
```

### 2. Navigate to the project

```bash
cd student-performance-prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will normally open at:

```text
http://localhost:8501
```

---

## 📈 Reports & Analysis

The repository contains detailed reports covering:

* Dataset inspection
* Exploratory data analysis
* Model comparison
* Hyperparameter tuning
* Metric verification
* Independent metric auditing
* Prediction verification
* Feature importance
* Model interpretability

These reports provide additional documentation of the machine learning workflow and evaluation process.

---

## ⚠️ Limitations

* The dataset is relatively small.
* The model's R² score is modest.
* Performance may differ on students from different populations or educational systems.
* Feature importance indicates model association and does not establish causality.
* `G1` and `G2` are intentionally excluded to prevent target leakage.
* Predictions should not be treated as definitive assessments of individual students.
* External validation would be required before real-world educational use.

---

## 🔮 Future Improvements

Potential improvements include:

* SHAP-based model explainability
* Prediction uncertainty estimates
* Additional machine learning algorithms
* More advanced feature engineering
* Improved visualizations
* External dataset validation
* Model monitoring
* Cloud infrastructure improvements
* Improved mobile responsiveness
* Automated model retraining

---

## 👨‍💻 Author

**Husam Ul Haq**

BS Computer Science

### Areas of Interest

* Machine Learning
* Artificial Intelligence
* Python
* Data Science
* Generative AI

### Links

* GitHub: https://github.com/Husamktk
* LinkedIn: https://www.linkedin.com/in/husamulhaq1

---

## 📌 Project Status

**Completed — Portfolio Ready**

The project includes:

* ✅ Complete machine learning pipeline
* ✅ Data analysis and preprocessing
* ✅ Model comparison
* ✅ Hyperparameter tuning
* ✅ Model evaluation
* ✅ Model verification
* ✅ Interpretability analysis
* ✅ Prediction pipeline
* ✅ Streamlit application
* ✅ Application testing
* ✅ GitHub repository
* ✅ Public Streamlit deployment

---

## ⚖️ Disclaimer

This project is intended for **educational, demonstration, and portfolio purposes**.

Predictions generated by this system should not be used as the sole basis for evaluating individual students or making educational decisions.
