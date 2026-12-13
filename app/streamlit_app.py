import streamlit as st
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from analysis.data_loader import load_student_data
import pandas as pd

data = load_student_data()

st.sidebar.title("Navigation")
selected_page = st.sidebar.radio("Go to", ["Dashboard", "Predict Performance", "Model Insights"])

total_students = len(data)
average_grade = data["G3"].mean()
highest_grade = data["G3"].max()
lowest_grade = data["G3"].min()

from ml.model import predict_student_grade

if selected_page == "Dashboard": 
    st.header("📊 Dashboard")
    #Configures browser title, icon and layout
    st.set_page_config(
        page_title="Student Performance Analyzer",
        page_icon="🎓",
        layout="wide"
    )

    st.sidebar.title("🎓 Student Analyzer")
    st.sidebar.caption("Machine Learning Application")

    #Displays the main heading
    st.title("🎓 Student Performance Analyzer")
    #Displays text or other content
    st.write(
        "An Interactive Machine Learning application "
        "to analyze and predict student academic performance"
    )
    #Adds a horizontal separator
    st.divider()
    #Displays a section heading
    #st.columns(4) creates four columns in a horizontal layout.
    #st.metric() displays a label and its corresponding value.
    st.header("Data Overview")
    col1, col2, col3, col4 = st.columns(4)
    with col1 :
        st.metric("Total Students", total_students)
    with col2 :
        st.metric("Average Final Grade", f"{average_grade: .2f}")
    with col3 :
        st.metric("Highest Grade", highest_grade)
    with col4 :
        st.metric("Lowest Grade", lowest_grade)

    st.divider()
    st.header("Student Performance Analysis")
    #Group students by final grade range
    grade_range = pd.cut(
        data["G3"],
        bins=[-0.1,5,10,15,20],
        labels=["0-5", "6-10", "11-15", "16-20"]
    )
    grade_distribution = grade_range.value_counts(sort=False)

    st.subheader("Final Grade Distribution")
    st.bar_chart(grade_distribution)

    st.subheader("Study Time vs Average Final Grade")
    studytime_performance = (data.groupby("studytime")["G3"].mean())
    studytime_performance.index = studytime_performance.index.map({
        1 : "Less than 2 hours",
        2 : "2-5 hours",
        3 : "5-10 hours",
        4 : "More than 10 hours"
    })
    st.bar_chart(studytime_performance)

elif selected_page == "Predict Performance" :
    st.header("🎯 Predict Student Performance")
    st.write(
        "Enter the student's academic details "
        "to predict their final mathematics grade."
    )
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1 :
            g1 = st.number_input(
                "First Period Grade (G1)",
                min_value=0,
                max_value=20,
                value=10
            )
            g2 = st.number_input(
                "Second Period Grade (G2)",
                min_value=0,
                max_value=20,
                value=10
            )

            studytime = st.selectbox(
                "Weekly Study Time",
                options=[1, 2, 3, 4],
                format_func=lambda x : {
                    1 : "Less than 2 hours",
                    2 : "2-5 hours",
                    3 : "5-10 hours",
                    4 : "More than 10 hours" 
                }[x]
            )
        with col2 :
            absences = st.number_input(
                "Number of Absences",
                min_value=0,
                value=0
            )
            failures = st.number_input(
                "Previous Failures",
                min_value=0,
                max_value=3,
                value=0
            )
            age = st.number_input(
                "Student Age",
                min_value=15,
                max_value=22,
                value=17
            )
        predict_button = st.form_submit_button("Predict Final Grade")

    if predict_button:
        student_data = pd.DataFrame(
            [[g1, g2, studytime, absences, failures, age]],
            columns=["G1", "G2", "studytime", "absences", "failures", "age"]
        )
        prediction = predict_student_grade(student_data)
        # st.success(f"Predicted Final Grade: {prediction} / 20")
        st.divider()
        st.subheader("Prediction Result")
        col1, col2 = st.columns(2)
        with col1 :
            st.metric("Predicted Final Grade", f"{prediction} / 20")
        with col2 :
            st.metric("Percentage", f"{(prediction) / 20 * 100 : .1f}%")
        st.progress(min(max(prediction / 20, 0.0), 1.0))

        if prediction >= 16 :
            st.success("Excellent predicted performance")
        elif prediction >= 11 :
            st.info("Good predicted performance")
        elif prediction >= 6 :
            st.warning("Moderate predicted performance")
        else :
            st.error("Low predicted performance")

elif selected_page == "Model Insights":
    st.header("🧠 Model Insights")
    st.write(
        "Explore the performance of different Machine Learning "
        "models trained to predict student final grades."
    )

    st.divider()
    st.header("Model Performance Comparison")
    comparison_data = pd.DataFrame({
        "Metric" : ["MAE", "MSE", "RMSE", "R2 Score"],
        "Linear Regression" : [1.33, 4.46, 2.11, 0.78],
        "Random Forest" : [1.04, 2.99, 1.73, 0.85]
    })
    st.dataframe(comparison_data, hide_index=True, use_container_width=True)
    st.divider()
    st.header("Final Model")
    st.success(
        "Random Forest Regressor was selected as the final model "
        "because it achieved better performance across all four "
        "test-set evaluation metrics."
    )

    st.divider()
    st.header("Random Forest Feature Importance")
    feature_importance = pd.DataFrame({
        "Feature" : ["G2", "Absences", "Age", "G1", "Studytime", "Failures"],
        "Importance" : [0.7858,0.1253,0.0333,0.0242,0.0205,0.0110]
    })

    feature_importance = feature_importance.sort_values(by="Importance", ascending=True)
    st.bar_chart(feature_importance.set_index("Feature"))
    st.caption(
        "Feature importance represents each feature's contribution "
        "to the Random Forest model's internal split decisions. "
        "It does not establish causation."
    )

    st.divider()
    st.header("Random Forest Evaluation Metrics")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("MAE", "1.04")

    with col2:
        st.metric("MSE", "2.99")

    with col3:
        st.metric("RMSE", "1.73")

    with col4:
        st.metric("R² Score", "0.85")

st.divider()
st.caption(
    "Student Performance Analyzer | Built with Python, "
    "Streamlit and Scikit-learn"
)

#Displays an informational message
# st.info(
#     "This application uses Machine Learning "
#     "to predict a students final mathematics grade"
# )