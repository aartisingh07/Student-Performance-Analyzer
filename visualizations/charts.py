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