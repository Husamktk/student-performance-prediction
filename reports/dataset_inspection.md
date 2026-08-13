# Dataset Inspection Report

## Files found in data/raw
- student-mat.csv
- student-por.csv
- student.zip
- student.txt
- student-merge.R

## Dataset 1: student-mat.csv
- Rows: 395
- Columns: 33
- Columns:
  - school
  - sex
  - age
  - address
  - famsize
  - Pstatus
  - Medu
  - Fedu
  - Mjob
  - Fjob
  - reason
  - guardian
  - traveltime
  - studytime
  - failures
  - schoolsup
  - famsup
  - paid
  - activities
  - nursery
  - higher
  - internet
  - romantic
  - famrel
  - freetime
  - goout
  - Dalc
  - Walc
  - health
  - absences
  - G1
  - G2
  - G3
- Data types (as loaded from CSV): all values are strings; semantically, the dataset contains both categorical/binary features and numeric/ordinal features.
- Missing values: 0 in every column.
- Unique values for target-related columns:
  - G3: 0, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 4, 5, 6, 7, 8, 9
  - G2: 0, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 4, 5, 6, 7, 8, 9
  - G1: 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 3, 4, 5, 6, 7, 8, 9

## Dataset 2: student-por.csv
- Rows: 649
- Columns: 33
- Columns:
  - school
  - sex
  - age
  - address
  - famsize
  - Pstatus
  - Medu
  - Fedu
  - Mjob
  - Fjob
  - reason
  - guardian
  - traveltime
  - studytime
  - failures
  - schoolsup
  - famsup
  - paid
  - activities
  - nursery
  - higher
  - internet
  - romantic
  - famrel
  - freetime
  - goout
  - Dalc
  - Walc
  - health
  - absences
  - G1
  - G2
  - G3
- Data types (as loaded from CSV): all values are strings; semantically, the dataset contains both categorical/binary features and numeric/ordinal features.
- Missing values: 0 in every column.
- Unique values for target-related columns:
  - G3: 0, 1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 5, 6, 7, 8, 9
  - G2: 0, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 5, 6, 7, 8, 9
  - G1: 0, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 4, 5, 6, 7, 8, 9

## Which dataset is more appropriate?
student-por.csv is slightly more appropriate for this project because it has more rows (649 vs 395), which can make a model more robust. Both datasets are suitable and share the same structure, so either would work well for a portfolio project.

## Potential data leakage issues
- The dataset includes G1 and G2, which are previous grades and are strongly related to the target G3. If the goal is to predict final performance from the very start of the term, using G1 and G2 would be inappropriate because they would leak information from the target period.
- If the project is intended to predict performance after some grades are already known, then G1/G2 may be acceptable as features, but this should be clearly documented.
- The dataset does not appear to contain obvious leakage from future events, but the use of prior grades should be handled carefully.
