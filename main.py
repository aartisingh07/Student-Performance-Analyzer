import pandas as pd
from analysis.data_loader import load_student_data
from analysis.data_analysis import(
    get_basic_statistics,
    get_grade_distribution,
    get_school_performance,
    get_studytime_performance
)
from visualizations.charts import(
    generate_grade_distribution,
    generate_grade_progression,
    generate_school_comparison,
    generate_studytime_chart
)
from ml.model import train_model, save_model, predict_student_grade
from ml.validation import (
    validate_grades,
    validate_absences,
    validate_age,
    validate_failures,
    validate_studytime,
    get_valid_input
)

data = load_student_data()

# print("Dataset loaded successfully")
# print("Shape: ", data.shape)
# print(data.head())

# print("\nBasic Statistics")
# print(get_basic_statistics(data))

# print("\nGrade Distribution")
# print(get_grade_distribution(data))

# print("\nStudy Time Performance")
# print(get_studytime_performance(data))

# print("\nSchool Performance")
# print(get_school_performance(data))

# print("\n==GENERATING CHARTS==")
# generate_grade_distribution(data)
# generate_studytime_chart(data)
# generate_school_comparison(data)
# generate_grade_progression(data)
# print("All charts generated successfully!")

# print("\n=MACHINE LEARNING=")
# model, results = train_model(data)
# print("Model trained successfully!")
# print("Evaluation Results:", results)

# save_model(model)

print("\n========== STUDENT GRADE PREDICTION ==========")
g1 = get_valid_input("Enter first period grade: ", float, validate_grades)
g2 = get_valid_input("Enter second period grade: ", float, validate_grades)
studytime = get_valid_input("Enter study time (1-4): ", int, validate_studytime)
absences = get_valid_input("Enter number of absences: ", int, validate_absences)
failures = get_valid_input("Enter previous failures: ", int, validate_failures)
age = get_valid_input("Enter student age: ", int, validate_age)
student = pd.DataFrame([{
    "G1": g1,
    "G2": g2,
    "studytime": studytime,
    "absences": absences,
    "failures": failures,
    "age": age
}])
predicted_grade = predict_student_grade(student)
print("\nPredicted Final Grade:", predicted_grade, "/ 20")