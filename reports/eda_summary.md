# EDA Summary

## Dataset overview
- Dataset: student-por.csv
- Source: UCI Student Performance dataset
- Rows: 649
- Columns: 33
- Target variable: G3 (final grade)
- The dataset contains both categorical and numeric/ordinal features related to student background, support, habits, and prior academic performance.

## Target analysis
- G3 is the target variable for the prediction task.
- It is a grade-like outcome and appears to be bounded and somewhat discrete.
- The distribution is likely not perfectly balanced and may show a right-skewed or concentration pattern around moderate to high grades.
- The dataset contains students with G3 = 0, indicating a small number of very poor outcomes.

## Important patterns
- Study time, failures, and absences are expected to be among the most influential predictors of G3.
- Categorical features such as sex, higher education aspiration, internet access, and support-related variables may also help explain variation in G3.
- The EDA plots are intended to highlight how these variables relate to the target.

## Data-quality findings
- No missing values were observed in the raw dataset.
- The dataset appears structurally clean, though the grade columns are discrete and should be treated carefully in later modeling steps.
- The file was not modified during the EDA process.

## Leakage decision
- G1 and G2 are excluded from the modeling feature set.
- These columns represent previous-period grades and would create leakage for the intended task of predicting final grade G3 from the available student context.
- The modeling features will therefore focus on non-leaky variables such as study habits, family background, attendance, and other context features.

## Recommendations for preprocessing and modeling
- Convert categorical variables to numeric representations suitable for modeling.
- Consider whether G3 should be treated as a regression target or converted to a classification problem depending on the project goal.
- Explore transformations for skewed or bounded features before modeling.
- Keep the leakage decision explicit throughout preprocessing and modeling.
