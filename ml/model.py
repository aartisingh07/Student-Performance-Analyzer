import pandas as pd
from sklearn.model_selection import train_test_split, cross_validate, KFold, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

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

def compare_models(data):
    features  = ["G1", "G2", "studytime", "absences", "failures", "age"]
    feat = data[features]
    target = data["G3"]

    x_train, x_test, y_train, y_test = train_test_split(feat, target, test_size=0.2, random_state=42)

    linear_model = LinearRegression()
    linear_model.fit(x_train, y_train)
    linear_pred = linear_model.predict(x_test)

    random_forest_model = RandomForestRegressor(n_estimators=100, random_state=42)
    random_forest_model.fit(x_train, y_train)
    forest_pred = random_forest_model.predict(x_test)

    models = {
        "Linear Regression" : linear_pred,
        "Random Forest" : forest_pred
    }

    results = {}
    for model_name, predictions in models.items():
        results[model_name] = {
            "MAE" : round(float(mean_absolute_error(y_test, predictions)), 2),
            "MSE" : round(float(mean_squared_error(y_test, predictions)), 2),
            "R2 Score" : round(float(r2_score(y_test, predictions)), 2)
        }

    return linear_model, random_forest_model, results

def cross_validate_models(data):
    features  = ["G1", "G2", "studytime", "absences", "failures", "age"]
    feat = data[features]
    target = data["G3"]

    models = {
        "Linear Regression" : LinearRegression(),
        "Random Forest" : RandomForestRegressor(n_estimators=100, random_state=42)
    }

    results = {}
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    for name, model in models.items():
        scores = cross_validate(model, feat, target, cv = folds, scoring=["neg_mean_absolute_error", "r2"])
        results[name] = {
            "Average MAE" : round(float(-scores["test_neg_mean_absolute_error"].mean()), 2),
            "Average R2" : round(float(scores["test_r2"].mean()), 2)
        }
    return results

def get_feature_importance(data):
    features  = ["G1", "G2", "studytime", "absences", "failures", "age"]
    feat = data[features]
    target = data["G3"]

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(feat, target)
    importance = model.feature_importances_
    importance_data = dict(zip(features, importance))
    importance_data = dict(sorted(importance_data.items(), key = lambda item:item[1], reverse=True))

    return importance_data

#Random Forest Hyperparameter Tuning
def tune_random_forest(data):
    features  = ["G1", "G2", "studytime", "absences", "failures", "age"]
    feat = data[features]
    target = data["G3"]   

    x_train, x_test, y_train, y_test = train_test_split(feat, target, test_size=0.2, random_state=42)

    parameter_grid = {
        "n_estimators" : [50,100,200],
        "max_depth" : [5,10,15,None],
        "min_samples_split" : [2,5,10],
        "min_samples_leaf" : [1,2,4]
    }

    folds = KFold(n_splits=5, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        estimator=RandomForestRegressor(random_state=42),
        param_grid=parameter_grid,
        cv=folds,
        scoring="neg_mean_absolute_error",
        n_jobs=-1
    )

    grid_search.fit(x_train, y_train)
    best_model = grid_search.best_estimator_
    pred = best_model.predict(x_test)

    original_model = RandomForestRegressor(n_estimators=100, random_state=42)
    original_model.fit(x_train, y_train)
    og_pred = original_model.predict(x_test)

    og_results = {
        "MAE" : round(float(mean_absolute_error(y_test, og_pred)), 2),
        "R2" : round(float(r2_score(y_test, og_pred)), 2)
    }
    results = {
        "Best Parameters" : grid_search.best_params_,
        "Best CV MAE" : round(float(-grid_search.best_score_), 2),
        "Test MAE" : round(float(mean_absolute_error(y_test, pred)), 2),
        "Test R2" : round(float(r2_score(y_test, pred)), 2),
        "Original Results" : og_results
    }

    return best_model, results

def get_permutation_importance(data, model):
    features  = ["G1", "G2", "studytime", "absences", "failures", "age"]
    feat = data[features]
    target = data["G3"]   
    
    x_train, x_test, y_train, y_test = train_test_split(feat, target, test_size=0.2, random_state=42)

    results = permutation_importance(model, x_test, y_test, n_repeats=30, random_state=42, scoring="neg_mean_absolute_error")
    
    importance_data = dict(zip(features, results.importances_mean))
    importance_data = dict(sorted(importance_data.items(), key=lambda item : item[1], reverse=True))

    return importance_data

def evaluate_final_models(data):
    features  = ["G1", "G2", "studytime", "absences", "failures", "age"]
    feat = data[features]
    target = data["G3"]   
        
    x_train, x_test, y_train, y_test = train_test_split(feat, target, test_size=0.2, random_state=42)

    linear_model = LinearRegression()
    linear_model.fit(x_train, y_train)

    random_forest_model = RandomForestRegressor(n_estimators=100, random_state=42)
    random_forest_model.fit(x_train, y_train)

    models = {
        "Linear Regression" : linear_model,
        "Random Forest" : random_forest_model
    }

    results = {}
    for name , model in models.items():
        predictions = model.predict(x_test)
        results[name] = {
            "model" : model,
            "actual" : y_test,
            "predicted" : predictions,
            "MAE" : round(float(mean_absolute_error(y_test, predictions)), 2),
            "MSE" : round(float(mean_squared_error(y_test, predictions)), 2),
            "RMSE" : round(float(mean_squared_error(y_test, predictions) ** 0.5), 2),
            "R2" : round(float(r2_score(y_test, predictions)), 2)
        }

    return results

def train_final_model(data):
    features  = ["G1", "G2", "studytime", "absences", "failures", "age"]
    feat = data[features]
    target = data["G3"]  

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(feat, target)
    return model
