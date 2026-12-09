import pandas as pd
import os

def load_student_data():
    file_path = os.path.join("dataset", "student-mat.csv")

    if not os.path.exists(file_path):
        raise FileNotFoundError("Student dataset not found")

    data = pd.read_csv(file_path, sep=";")
    return data