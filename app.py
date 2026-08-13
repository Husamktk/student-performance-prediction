import streamlit as st
from pathlib import Path

from src.preprocess import build_feature_spec, load_data
from src.predict import predict_g3_for_student


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "raw" / "student-por.csv"


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_feature_data():
    df = load_data(DATA_PATH)
    spec = build_feature_spec(df)
    return df, spec


df, spec = load_feature_data()


# ============================================================
# HEADER
# ============================================================

st.title("🎓 Student Performance Predictor")

st.write(
    "Estimate a student's final grade (G3) using the trained "
    "RandomForestRegressor model."
)

st.info(
    "💡 Select the options that best describe the student, then click "
    "**Predict Final Grade**. G1 and G2 are intentionally excluded "
    "to prevent data leakage."
)


# ============================================================
# INPUT DICTIONARY
# ============================================================

inputs = {}


# ============================================================
# STUDENT PROFILE
# ============================================================

st.header("👤 Student Profile")

col1, col2, col3 = st.columns(3)


# ---------------- SCHOOL ----------------

with col1:

    school_options = {
        "GP — Gabriel Pereira": "GP",
        "MS — Mousinho da Silveira": "MS",
    }

    selected_school = st.selectbox(
        "School",
        list(school_options.keys()),
        help="GP = Gabriel Pereira, MS = Mousinho da Silveira.",
    )

    inputs["school"] = school_options[selected_school]


# ---------------- SEX ----------------

with col2:

    sex_options = {
        "F — Female": "F",
        "M — Male": "M",
    }

    selected_sex = st.selectbox(
        "Sex",
        list(sex_options.keys()),
        help="F = Female, M = Male.",
    )

    inputs["sex"] = sex_options[selected_sex]


# ---------------- AGE ----------------

with col3:

    inputs["age"] = st.number_input(
        "Age",
        min_value=15,
        max_value=22,
        value=17,
        step=1,
        help="Student's age.",
    )


col1, col2, col3 = st.columns(3)


# ---------------- ADDRESS ----------------

with col1:

    address_options = {
        "R — Rural": "R",
        "U — Urban": "U",
    }

    selected_address = st.selectbox(
        "Address",
        list(address_options.keys()),
        help="R = Rural area, U = Urban area.",
    )

    inputs["address"] = address_options[selected_address]


# ---------------- FAMILY SIZE ----------------

with col2:

    famsize_options = {
        "LE3 — 3 or fewer family members": "LE3",
        "GT3 — More than 3 family members": "GT3",
    }

    selected_famsize = st.selectbox(
        "Family Size",
        list(famsize_options.keys()),
        help="LE3 = 3 or fewer people, GT3 = more than 3 people.",
    )

    inputs["famsize"] = famsize_options[selected_famsize]


# ---------------- PARENTS COHABITATION ----------------

with col3:

    pstatus_options = {
        "T — Parents living together": "T",
        "A — Parents living apart": "A",
    }

    selected_pstatus = st.selectbox(
        "Parents' Cohabitation",
        list(pstatus_options.keys()),
        help="T = Parents living together, A = Parents living apart.",
    )

    inputs["Pstatus"] = pstatus_options[selected_pstatus]


col1, col2, col3 = st.columns(3)


# ---------------- NURSERY ----------------

with col1:

    nursery_options = {
        "Yes": "yes",
        "No": "no",
    }

    selected_nursery = st.selectbox(
        "Attended Nursery",
        list(nursery_options.keys()),
        help="Whether the student attended nursery school.",
    )

    inputs["nursery"] = nursery_options[selected_nursery]


# ---------------- HIGHER EDUCATION ----------------

with col2:

    higher_options = {
        "Yes — Wants higher education": "yes",
        "No — Does not want higher education": "no",
    }

    selected_higher = st.selectbox(
        "Wants Higher Education",
        list(higher_options.keys()),
        help="Whether the student wants to continue to higher education.",
    )

    inputs["higher"] = higher_options[selected_higher]


# ---------------- INTERNET ----------------

with col3:

    internet_options = {
        "Yes": "yes",
        "No": "no",
    }

    selected_internet = st.selectbox(
        "Internet Access at Home",
        list(internet_options.keys()),
        help="Whether the student has internet access at home.",
    )

    inputs["internet"] = internet_options[selected_internet]


# ---------------- ROMANTIC RELATIONSHIP ----------------

romantic_options = {
    "Yes — Currently in a relationship": "yes",
    "No — Not in a relationship": "no",
}

selected_romantic = st.selectbox(
    "Romantic Relationship",
    list(romantic_options.keys()),
    help="Whether the student is currently in a romantic relationship.",
)

inputs["romantic"] = romantic_options[selected_romantic]


# ============================================================
# FAMILY & SUPPORT
# ============================================================

st.header("👨‍👩‍👧 Family & Support")


# ---------------- MOTHER EDUCATION ----------------

col1, col2 = st.columns(2)

with col1:

    medu_options = {
        "0 — None": 0,
        "1 — Primary education": 1,
        "2 — 5th–9th grade": 2,
        "3 — Secondary education": 3,
        "4 — Higher education": 4,
    }

    selected_medu = st.selectbox(
        "Mother's Education",
        list(medu_options.keys()),
        help="Select the mother's highest education level.",
    )

    inputs["Medu"] = medu_options[selected_medu]


# ---------------- FATHER EDUCATION ----------------

with col2:

    fedu_options = {
        "0 — None": 0,
        "1 — Primary education": 1,
        "2 — 5th–9th grade": 2,
        "3 — Secondary education": 3,
        "4 — Higher education": 4,
    }

    selected_fedu = st.selectbox(
        "Father's Education",
        list(fedu_options.keys()),
        help="Select the father's highest education level.",
    )

    inputs["Fedu"] = fedu_options[selected_fedu]


# ---------------- JOBS ----------------

col1, col2 = st.columns(2)

with col1:

    mjob_options = {
        "Teacher": "teacher",
        "Health sector": "health",
        "Services": "services",
        "At home": "at_home",
        "Other": "other",
    }

    selected_mjob = st.selectbox(
        "Mother's Job",
        list(mjob_options.keys()),
        help="Main occupation of the student's mother.",
    )

    inputs["Mjob"] = mjob_options[selected_mjob]


with col2:

    fjob_options = {
        "Teacher": "teacher",
        "Health sector": "health",
        "Services": "services",
        "At home": "at_home",
        "Other": "other",
    }

    selected_fjob = st.selectbox(
        "Father's Job",
        list(fjob_options.keys()),
        help="Main occupation of the student's father.",
    )

    inputs["Fjob"] = fjob_options[selected_fjob]


# ---------------- REASON & GUARDIAN ----------------

col1, col2 = st.columns(2)

with col1:

    reason_options = {
        "Close to home": "home",
        "Reputation of school": "reputation",
        "Course preference": "course",
        "Other reason": "other",
    }

    selected_reason = st.selectbox(
        "Reason for Choosing School",
        list(reason_options.keys()),
        help="Main reason for choosing the school.",
    )

    inputs["reason"] = reason_options[selected_reason]


with col2:

    guardian_options = {
        "Mother": "mother",
        "Father": "father",
        "Other guardian": "other",
    }

    selected_guardian = st.selectbox(
        "Guardian",
        list(guardian_options.keys()),
        help="The student's main guardian.",
    )

    inputs["guardian"] = guardian_options[selected_guardian]


# ---------------- SCHOOL SUPPORT & FAMILY SUPPORT ----------------

col1, col2 = st.columns(2)

with col1:

    schoolsup_options = {
        "Yes — Receives extra educational support": "yes",
        "No — Does not receive extra support": "no",
    }

    selected_schoolsup = st.selectbox(
        "Extra Educational Support",
        list(schoolsup_options.keys()),
        help="Whether the student receives additional educational support.",
    )

    inputs["schoolsup"] = schoolsup_options[selected_schoolsup]


with col2:

    famsup_options = {
        "Yes — Receives family educational support": "yes",
        "No — Does not receive family support": "no",
    }

    selected_famsup = st.selectbox(
        "Family Educational Support",
        list(famsup_options.keys()),
        help="Whether the family provides educational support.",
    )

    inputs["famsup"] = famsup_options[selected_famsup]


# ---------------- PAID CLASSES & ACTIVITIES ----------------

col1, col2 = st.columns(2)

with col1:

    paid_options = {
        "Yes — Attends paid extra classes": "yes",
        "No — Does not attend paid extra classes": "no",
    }

    selected_paid = st.selectbox(
        "Paid Extra Classes",
        list(paid_options.keys()),
        help="Whether the student attends paid extra classes.",
    )

    inputs["paid"] = paid_options[selected_paid]


with col2:

    activities_options = {
        "Yes — Participates in activities": "yes",
        "No — Does not participate": "no",
    }

    selected_activities = st.selectbox(
        "Extracurricular Activities",
        list(activities_options.keys()),
        help="Whether the student participates in extracurricular activities.",
    )

    inputs["activities"] = activities_options[selected_activities]


# ============================================================
# STUDY & STUDENT HABITS
# ============================================================

st.header("📚 Study & Student Habits")


# ---------------- TRAVEL TIME ----------------

col1, col2 = st.columns(2)

with col1:

    traveltime_options = {
        "1 — Less than 15 minutes": 1,
        "2 — 15–30 minutes": 2,
        "3 — 30–60 minutes": 3,
        "4 — More than 60 minutes": 4,
    }

    selected_travel = st.selectbox(
        "Travel Time",
        list(traveltime_options.keys()),
        help="Approximate travel time between home and school.",
    )

    inputs["traveltime"] = traveltime_options[selected_travel]


# ---------------- STUDY TIME ----------------

with col2:

    studytime_options = {
        "1 — Less than 2 hours/week": 1,
        "2 — 2–5 hours/week": 2,
        "3 — 5–10 hours/week": 3,
        "4 — More than 10 hours/week": 4,
    }

    selected_studytime = st.selectbox(
        "Study Time",
        list(studytime_options.keys()),
        help="Weekly study time outside school.",
    )

    inputs["studytime"] = studytime_options[selected_studytime]


# ---------------- FAILURES ----------------

col1, col2 = st.columns(2)

with col1:

    failures_options = {
        "0 — No previous failures": 0,
        "1 — One previous failure": 1,
        "2 — Two previous failures": 2,
        "3 — Three or more failures": 3,
    }

    selected_failures = st.selectbox(
        "Past Class Failures",
        list(failures_options.keys()),
        help="Number of previous class failures.",
    )

    inputs["failures"] = failures_options[selected_failures]


# ---------------- FAMILY RELATIONSHIP ----------------

with col2:

    famrel_options = {
        "1 — Very bad": 1,
        "2 — Bad": 2,
        "3 — Average": 3,
        "4 — Good": 4,
        "5 — Excellent": 5,
    }

    selected_famrel = st.selectbox(
        "Family Relationship Quality",
        list(famrel_options.keys()),
        help="Quality of the student's relationship with their family.",
    )

    inputs["famrel"] = famrel_options[selected_famrel]


# ---------------- FREE TIME ----------------

col1, col2 = st.columns(2)

with col1:

    freetime_options = {
        "1 — Very little": 1,
        "2 — Little": 2,
        "3 — Average": 3,
        "4 — A lot": 4,
        "5 — Very much": 5,
    }

    selected_freetime = st.selectbox(
        "Free Time",
        list(freetime_options.keys()),
        help="Amount of free time after school.",
    )

    inputs["freetime"] = freetime_options[selected_freetime]


# ---------------- GOING OUT ----------------

with col2:

    goout_options = {
        "1 — Very rarely": 1,
        "2 — Rarely": 2,
        "3 — Sometimes": 3,
        "4 — Often": 4,
        "5 — Very often": 5,
    }

    selected_goout = st.selectbox(
        "Going Out With Friends",
        list(goout_options.keys()),
        help="How frequently the student goes out with friends.",
    )

    inputs["goout"] = goout_options[selected_goout]


# ---------------- HEALTH ----------------

col1, col2 = st.columns(2)

with col1:

    health_options = {
        "1 — Very bad": 1,
        "2 — Bad": 2,
        "3 — Average": 3,
        "4 — Good": 4,
        "5 — Very good": 5,
    }

    selected_health = st.selectbox(
        "Health Status",
        list(health_options.keys()),
        help="Current health status of the student.",
    )

    inputs["health"] = health_options[selected_health]


# ---------------- ABSENCES ----------------

with col2:

    inputs["absences"] = st.number_input(
        "Number of Absences",
        min_value=0,
        max_value=93,
        value=4,
        step=1,
        help="Total number of school absences.",
    )


# ============================================================
# ALCOHOL CONSUMPTION
# ============================================================

st.header("🍹 Alcohol Consumption")

st.caption(
    "The trained model currently uses the original dataset's 1–5 scale "
    "for alcohol consumption."
)


# ---------------- WORKDAY ALCOHOL ----------------

col1, col2 = st.columns(2)

with col1:

    dalc_options = {
        "1 — Very low": 1,
        "2 — Low": 2,
        "3 — Medium": 3,
        "4 — High": 4,
        "5 — Very high": 5,
    }

    selected_dalc = st.selectbox(
        "Workday Alcohol Use",
        list(dalc_options.keys()),
        help="Alcohol consumption during weekdays.",
    )

    inputs["Dalc"] = dalc_options[selected_dalc]


# ---------------- WEEKEND ALCOHOL ----------------

with col2:

    walc_options = {
        "1 — Very low": 1,
        "2 — Low": 2,
        "3 — Medium": 3,
        "4 — High": 4,
        "5 — Very high": 5,
    }

    selected_walc = st.selectbox(
        "Weekend Alcohol Use",
        list(walc_options.keys()),
        help="Alcohol consumption during weekends.",
    )

    inputs["Walc"] = walc_options[selected_walc]


# ============================================================
# PREDICTION BUTTON
# ============================================================

st.divider()

st.subheader("🎯 Generate Prediction")

st.write(
    "After reviewing the information above, click the button below "
    "to estimate the student's final grade."
)


if st.button(
    "🎯 Predict Final Grade",
    type="primary",
    use_container_width=True,
):

    try:

        prediction = predict_g3_for_student(inputs)

        st.success("✅ Prediction generated successfully!")

        st.metric(
            label="Predicted Final Grade (G3)",
            value=f"{prediction:.2f} / 20",
        )

        # ---------------- INTERPRETATION ----------------

        if prediction >= 16:

            st.info(
                "📈 The model estimates a relatively high final grade."
            )

        elif prediction >= 12:

            st.info(
                "📊 The model estimates a moderate-to-good final grade."
            )

        elif prediction >= 10:

            st.info(
                "📊 The model estimates a passing-range final grade."
            )

        else:

            st.info(
                "📉 The model estimates a lower final grade."
            )

    except Exception as exc:

        st.error(f"❌ Prediction error: {exc}")


# ============================================================
# MODEL INFORMATION
# ============================================================

st.divider()

st.subheader("ℹ️ Model Information")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Model", "Random Forest")

with col2:
    st.metric("Input Features", "30")

with col3:
    st.metric("Target", "G3")

with col4:
    st.metric("Excluded", "G1 & G2")


st.caption(
    "G1 and G2 are excluded because they are earlier grades and could "
    "introduce data leakage into the prediction."
)


# ============================================================
# DISCLAIMER
# ============================================================

st.warning(
    "⚠️ This prediction is an estimate generated by a machine learning model. "
    "It should not be treated as a definitive assessment of a student's "
    "ability or future academic performance."
)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "🎓 Student Performance Prediction | Machine Learning Project"
)