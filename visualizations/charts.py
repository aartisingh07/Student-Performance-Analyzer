import matplotlib.pyplot as plt
import seaborn as sns
import os

OUTPUT_DIR = "generated_charts"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def generate_grade_distribution(data) :
    plt.figure(figsize=(8,5))
    sns.histplot(data["G3"], bins=10, color="skyblue", edgecolor="black")

    plt.title("Distribution of Final Grades")
    plt.xlabel("Final Grade")
    plt.ylabel("Number of Students")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "grade_distribution.png"))
    plt.close()


def generate_studytime_chart(data):
    average_grades = data.groupby("studytime")["G3"].mean()

    plt.figure(figsize=(8, 5))
    plt.bar(average_grades.index, average_grades.values, color="seagreen")

    plt.title("Study Time vs Average Final Grade")
    plt.xlabel("Study Time Category")
    plt.ylabel("Average Final Grade")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "studytime_performance.png"))
    plt.close()

def generate_school_comparison(data):
    average_grades = data.groupby("school")["G3"].mean()

    plt.figure(figsize=(8, 5))
    plt.bar(average_grades.index, average_grades.values, color="orange")

    plt.title("School-wise Average Final Grade")
    plt.xlabel("School")
    plt.ylabel("Average Final Grade")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "school_comparison.png"))
    plt.close()

def generate_grade_progression(data):
    average_grades = [
        data["G1"].mean(),
        data["G2"].mean(),
        data["G3"].mean()
    ]

    periods = ["G1", "G2", "G3"]

    plt.figure(figsize=(8, 5))

    plt.plot(periods, average_grades, marker="o", color="purple")

    plt.title("Average Grade Progression")
    plt.xlabel("Examination Period")
    plt.ylabel("Average Grade")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "grade_progression.png"))
    plt.close()

def generate_correlation_heatmap(data):
    numerical_data = data.select_dtypes(include="number")
    correlation = numerical_data.corr()

    plt.figure(figsize=(14, 10))
    sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()

    os.makedirs("generated_charts", exist_ok=True)
    plt.savefig("generated_charts/correlation_heatmap.png")
    plt.close()

def generate_feature_importance_chart(importance):
    features = list(importance.keys())
    scores = list(importance.values())

    plt.figure(figsize=(10,6))
    sns.barplot(x=scores, y=features)
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance Score")
    plt.ylabel("Features")
    plt.tight_layout()
    os.makedirs("generated_charts", exist_ok=True)
    plt.savefig("generated_charts/feature_importance.png")
    plt.close()

def generate_actual_vs_predicted(results):
    import os
    import matplotlib.pyplot as plt

    os.makedirs("generated_charts", exist_ok=True)

    for name, result in results.items():
        actual = result["actual"]
        predicted = result["predicted"]

        plt.figure(figsize=(8,6))
        plt.scatter(actual, predicted)
        plt.plot([0,20], [0,20], linestyle="--")
        plt.xlabel("Actual Grades")
        plt.ylabel("Predicted Grades")
        plt.title(f"Actual vs Predicted - {name}")
        plt.xlim(0,20)
        plt.ylim(0,20)
        plt.tight_layout()

        filename = name.lower().replace(" ", "_")
        plt.savefig(f"generated_charts/{filename}_actual_vs_predicted.png")
        plt.close()

def generate_residual_plots(results):
    import os
    import matplotlib.pyplot as plt

    os.makedirs("generated_charts", exist_ok=True)

    for name, result in results.items():
        actual = result["actual"]
        predicted = result["predicted"]

        residuals = actual - predicted

        plt.figure(figsize=(8, 6))
        plt.scatter(predicted, residuals)
        plt.axhline(y=0, linestyle="--")
        plt.xlabel("Predicted Grades")
        plt.ylabel("Residuals")
        plt.title(f"Residual Plot - {name}")
        plt.tight_layout()

        filename = name.lower().replace(" ", "_")
        plt.savefig(f"generated_charts/{filename}_residuals.png")
        plt.close()