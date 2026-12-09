import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

def train_model(data) :
    features = ["G1", "G2", "studytime", "absences", "failures", "age"]

    feat = data[features]
    target = data["G3"]

    x_train, x_test, y_train, y_test = train_test_split(feat, target, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(x_train, y_train)

    pred = model.predict(x_test)

    results = {
        #Average absolute difference between actual and predicted grades. Lower is better.
        "MAE" : round(float(mean_absolute_error(y_test, pred)), 2),
        #Average squared prediction error. Lower is better.
        "MSE" : round(float(mean_squared_error(y_test, pred)), 2),
        #Measures how much variation in the target is explained by the model. Closer to 1 is generally better.
        "R2 Score" : round(float(r2_score(y_test, pred)), 2)
    }

    return model, results

def save_model(model):
    joblib.dump(model, "ml/saved_model.pkl")
    print("Model Saved Successfully")

def load_model():
    return joblib.load("ml/saved_model.pkl")

def predict_student_grade(student_data):
    model = load_model()
    prediction  = model.predict(student_data)

    return round(float(prediction[0]), 2)