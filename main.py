import pandas as pd
from analysis.data_loader import load_student_data
from analysis.data_analysis import(
    get_basic_statistics,
    get_grade_distribution,
    get_school_performance,
    get_studytime_performance,
    get_data_quality_report,
    detect_outliers,
    get_target_correlations
)
from visualizations.charts import(
    generate_grade_distribution,
    generate_grade_progression,
    generate_school_comparison,
    generate_studytime_chart,
    generate_correlation_heatmap,
    generate_feature_importance_chart,
    generate_actual_vs_predicted,
    generate_residual_plots
)
from ml.model import (
    train_model, 
    save_model, 
    predict_student_grade, 
    compare_models,
    cross_validate_models,
    get_feature_importance,
    tune_random_forest,
    get_permutation_importance,
    evaluate_final_models,
    train_final_model
)
from ml.validation import (
    validate_grades,
    validate_absences,
    validate_age,
    validate_failures,
    validate_studytime,
    get_valid_input
)
from analysis.eda import generate_dataset_overview

data = load_student_data()
# generate_dataset_overview(data)

# print("\nData Quality Report")
# quality_report = get_data_quality_report(data)
# for section, result in quality_report.items():
#     print(f"\n{section.replace('_', ' ').title()}:")
#     print(result)

# print("\nOutlier Detection")
# for column in ["age", "absences", "G1", "G2", "G3"]:
#     print(detect_outliers(data, column))

# print("\nFeature Correlations with G3")
# correlations = get_target_correlations(data)
# for feature, correlation in correlations.items():
#     print((f"{feature} : {correlation}"))
    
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

# print("\n=MACHINE LEARNING=")
# model, results = train_model(data)
# print("Model trained successfully!")
# print("Evaluation Results:", results)

# save_model(model)

# print("\nModel Comparison")
# linear_model, rf_model, results = compare_models(data)
# for model_name, metrics in results.items() :
#     print(f"\n{model_name}")
#     print(metrics)

# print("\n5-Fold Cross-Validation")
# cv_results = cross_validate_models(data)
# for model_name, metrics in cv_results.items():
#     print(f"\n{model_name}")
#     print(metrics)

# print("\nRandom Forest Feature Importance")
# importance = get_feature_importance(data)
# for feature, score in importance.items():
#     print(f"{feature} : {score : .4f}")

# print("\nRandom Forest Hyperparameter Tuning")
# best_model, tuning_results = tune_random_forest(data)
# print(tuning_results)

# importance = get_permutation_importance(data, best_model)
# print("\nPermutation Importance")
# for feature, score in importance.items():
#     print(f"{feature} : {score:.4f}")

# final_results = evaluate_final_models(data)
# print("\nFinal Model Evaluation")
# for name, result in final_results.items():
#     print(f"\n{name}")
#     print("MAE: ", result["MAE"])
#     print("MSE: ", result["MSE"])
#     print("RMSE: ", result["RMSE"])
#     print("R2: ", result["R2"])

# final_model = train_final_model(data)
# save_model(final_model)
# print("\nFinal Random Forest Model saved successfully")

# print("\n==GENERATING CHARTS==")
# generate_grade_distribution(data)
# generate_studytime_chart(data)
# generate_school_comparison(data)
# generate_grade_progression(data)
# print("All charts generated successfully!")
# generate_correlation_heatmap(data)
# print("Correlation heatmap generated successfully")
# generate_feature_importance_chart(importance)
# generate_actual_vs_predicted(final_results)
# generate_residual_plots(final_results)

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