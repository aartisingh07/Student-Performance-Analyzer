# Student Performance Analyzer 📊

A Python-based Machine Learning project that analyzes student academic performance and predicts final examination grades using historical student data.

The project explores the complete Machine Learning workflow, starting from data loading and exploratory data analysis (EDA) to model training, evaluation, optimization, and prediction.

## 🎯 Project Objectives

- Analyze student academic performance using historical data.
- Identify patterns and relationships between student attributes and final grades.
- Explore and visualize important dataset characteristics.
- Train and compare different Machine Learning regression models.
- Evaluate model performance using appropriate regression metrics.
- Optimize the selected model through hyperparameter tuning.
- Predict a student's final grade using a trained Machine Learning model.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualizations |
| Scikit-learn | Machine Learning algorithms and evaluation |
| Joblib | Saving and loading trained models |

## 📂 Project Structure

```text
Student_Performance_Analyzer/
│
├── analysis/
│   ├── data_analysis.py
│   ├── data_loader.py
│   ├── eda.py
│   └── __init__.py
│
├── dataset/
│   └── student-mat.csv
│
├── generated_charts/
│   ├── correlation_heatmap.png
│   ├── feature_importance.png
│   ├── grade_distribution.png
│   ├── grade_progression.png
│   ├── linear_regression_actual_vs_predicted.png
│   ├── linear_regression_residuals.png
│   ├── random_forest_actual_vs_predicted.png
│   ├── random_forest_residuals.png
│   ├── school_comparison.png
│   └── studytime_performance.png
│
├── ml/
│   ├── model.py
│   ├── validation.py
│   ├── saved_model.pkl
│   └── __init__.py
│
├── visualizations/
│   └── charts.py
│
├── main.py
├── practice.py
├── requirements.txt
└── .gitignore
```

## 📊 Dataset

The project uses the Student Performance dataset, specifically the Mathematics dataset (`student-mat.csv`).

**Dataset information:**

- Total records: 395 students
- Total attributes: 33
- Target variable: `G3` (final grade)
- Grade range: 0–20
- CSV delimiter: Semicolon (`;`)

### Features Used for Prediction

The final prediction model uses six input features:

| Feature | Description |
|---|---|
| G1 | First period grade |
| G2 | Second period grade |
| studytime | Weekly study time category |
| absences | Number of school absences |
| failures | Number of previous class failures |
| age | Student's age |

**Target variable:** `G3`, representing the student's final Mathematics grade.

## 🔍 Phase 1: Data Analysis and Initial Model

### 1. Data Loading

Loaded the dataset using Pandas and performed initial inspection to understand its structure, dimensions, columns, and data types.

### 2. Exploratory Data Analysis (EDA)

Performed exploratory analysis to identify patterns in student performance.

The analysis included:

- Basic statistical summaries.
- Final grade distribution.
- Average performance based on study time.
- School-wise performance comparison.
- Grade progression across examination periods.
- Correlation analysis between numerical features.

### 3. Data Quality Analysis

Investigated the dataset for:

- Missing values.
- Duplicate records.
- Minimum and maximum values.
- Potential outliers using the Interquartile Range (IQR) method.

No missing values or duplicate records were identified.

Potential outliers were investigated rather than automatically removed, since statistically unusual values are not necessarily incorrect observations.

### 4. Linear Regression

Started with Linear Regression as the baseline regression model.

**Initial evaluation:**

| Metric | Result |
|---|---:|
| MAE | 1.33 |
| MSE | 4.46 |
| RMSE | 2.11 |
| R² Score | 0.78 |

The model achieved an R² score of 0.78 on the held-out test set.

## 🤖 Phase 2: Model Comparison and Optimization

### 1. Random Forest Regression

Introduced Random Forest Regressor to compare its performance against Linear Regression.

Random Forest combines predictions from multiple decision trees to produce a final prediction.

**Initial model comparison:**

| Metric | Linear Regression | Random Forest |
|---|---:|---:|
| MAE | 1.33 | 1.04 |
| MSE | 4.46 | 2.99 |
| RMSE | 2.11 | 1.73 |
| R² Score | 0.78 | 0.85 |

Random Forest performed better across all four evaluation metrics on the held-out test set.

### 2. Cross-Validation

Implemented 5-fold cross-validation using shuffled K-Fold splitting.

This helped evaluate model performance across multiple training and validation splits instead of relying on a single split.

**Cross-validation results:**

| Model | Average MAE | Average R² |
|---|---:|---:|
| Linear Regression | 1.20 | 0.82 |
| Random Forest | 0.98 | 0.88 |

Random Forest achieved better average performance across the five validation folds.

### 3. Feature Importance Analysis

Used the built-in feature importance functionality of Random Forest to understand which features contributed most to the model's predictions.

**Feature importance results:**

| Feature | Importance |
|---|---:|
| G2 | 0.7858 |
| absences | 0.1253 |
| age | 0.0333 |
| G1 | 0.0242 |
| studytime | 0.0205 |
| failures | 0.0110 |

G2 was identified as the most influential feature in the trained Random Forest model.

### 4. Hyperparameter Tuning

Implemented GridSearchCV to identify suitable Random Forest hyperparameters.

The search evaluated 108 parameter combinations using 5-fold cross-validation.

**Best parameters identified:**

```python
{
    "max_depth": 5,
    "min_samples_leaf": 4,
    "min_samples_split": 10,
    "n_estimators": 50
}
```

**Tuned model results:**

| Metric | Result |
|---|---:|
| Best CV MAE | 0.94 |
| Test MAE | 1.06 |
| Test R² | 0.86 |

The tuned model was also compared against the original Random Forest model. Their test performance was very similar, with the original model achieving a slightly lower MAE.

### 5. Permutation Importance

Implemented permutation importance to evaluate the effect of individual features on model performance.

Unlike built-in feature importance, this method measures how much prediction performance changes when a feature's values are randomly shuffled.

**Results:**

| Feature | Permutation Importance |
|---|---:|
| G2 | 3.7206 |
| absences | 0.4088 |
| age | 0.0541 |
| G1 | 0.0152 |
| failures | 0.0002 |
| studytime | -0.0005 |

G2 had the largest impact on model performance.

### 6. Final Model Evaluation

Compared Linear Regression and the original Random Forest model using the same 80/20 train-test split.

| Metric | Linear Regression | Random Forest |
|---|---:|---:|
| MAE | 1.33 | 1.04 |
| MSE | 4.46 | 2.99 |
| RMSE | 2.11 | 1.73 |
| R² Score | 0.78 | 0.85 |

Based on the evaluation results, Random Forest was selected as the final model.

The final Random Forest model was trained using the complete dataset and saved using Joblib.

### 7. Residual Analysis

Generated residual plots to examine prediction errors.

Residuals were observed on both sides of zero and were randomly scattered without an obvious systematic pattern.

This provided additional evidence that the selected model was not consistently overpredicting or underpredicting across the prediction range.

## 📈 Visualizations

The project generates the following visualizations:

### Exploratory Data Analysis

**Grade Distribution**

![Grade Distribution](generated_charts/grade_distribution.png)

**Study Time vs Performance**

![Study Time Performance](generated_charts/studytime_performance.png)

**School Performance Comparison**

![School Comparison](generated_charts/school_comparison.png)

**Grade Progression**

![Grade Progression](generated_charts/grade_progression.png)

**Correlation Heatmap**

![Correlation Heatmap](generated_charts/correlation_heatmap.png)

### Machine Learning Visualizations

**Random Forest Feature Importance**

![Feature Importance](generated_charts/feature_importance.png)

**Random Forest: Actual vs Predicted**

![Actual vs Predicted](generated_charts/random_forest_actual_vs_predicted.png)

**Random Forest: Residual Analysis**

![Residual Analysis](generated_charts/random_forest_residuals.png)

## 🔮 Student Grade Prediction

The project includes a command-line interface that accepts student information and predicts the final Mathematics grade using the saved Random Forest model.

**Sample input:**

| Feature | Value |
|---|---:|
| First period grade | 17 |
| Second period grade | 18 |
| Study time | 3 |
| Absences | 8 |
| Previous failures | 2 |
| Age | 19 |

**Sample output:**

```text
========== STUDENT GRADE PREDICTION ==========

Enter first period grade: 17
Enter second period grade: 18
Enter study time (1-4): 3
Enter number of absences: 8
Enter previous failures: 2
Enter student age: 19

Predicted Final Grade: 18.32 / 20
```

## ⚙️ Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/aartisingh07/Student-Performance-Analyzer.git
```

### 2. Navigate to the project directory

```bash
cd Student_Performance_Analyzer
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the project

```bash
python main.py
```

## 📚 Key Learnings

Through this project, I explored and implemented:

- Data loading, cleaning, and preprocessing.
- Exploratory Data Analysis.
- Statistical analysis and data visualization.
- Linear Regression and Random Forest Regression.
- Train-test splitting and cross-validation.
- Regression evaluation metrics: MAE, MSE, RMSE, and R².
- Feature importance and permutation importance.
- Hyperparameter optimization using GridSearchCV.
- Residual analysis.
- Model persistence using Joblib.
- Making predictions using a saved Machine Learning model.

## ⚠️ Important Note

The current prediction model uses G1 and G2 as input features. Therefore, it predicts final grades after the first two examination periods, rather than predicting student performance at the beginning of the academic year.

The model's predictions are based on patterns in the available historical dataset and should not be treated as guaranteed academic outcomes.

## 👩‍💻 Author

**Aarti Singh**

- GitHub: [aartisingh07](https://github.com/aartisingh07)

---

*This project was developed as a hands-on learning journey to understand and implement the end-to-end Machine Learning workflow using Python.*