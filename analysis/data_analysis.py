#Returns overall information about student
def get_basic_statistics(data):
    statistics = {
        "total_students" : len(data),
        "average_grade" : round(data["G3"].mean(), 2),
        "highest_grade" : int(data["G3"].max()),
        "lowest_grade" : int(data["G3"].min()),
        "median_grade" : round(data["G3"].median(), 2)
    }
    return statistics

#Divides students into grade ranges and counts how many fall into each ranges
def get_grade_distribution(data) :
    distribution = {
        "0-5" : len(data[(data["G3"] >= 0) & (data["G3"] <= 5)]),
        "6-10" : len(data[(data["G3"] >= 6) & (data["G3"] <= 10)]),
        "11-15" : len(data[(data["G3"] >= 11) & (data["G3"] <= 15)]),
        "16-20" : len(data[(data["G3"] >= 16) & (data["G3"] <= 20)])
    }
    return distribution

#Groups students by study time and calculates their average final grade
def get_studytime_performance(data) :
    result = data.groupby("studytime")["G3"].mean()
    return result.round(2).to_dict()

#Compares average final grades between schools
def get_school_performance(data):
    result = data.groupby("school")["G3"].mean()
    return result.round(2).to_dict()

def get_data_quality_report(data):
    total_missing = data.isnull().sum().sum()
    missing_per_column = data.isnull().sum()
    missing_percentage = (missing_per_column / len(data)) * 100
    minimum_values = data.select_dtypes(include="number").min()
    maximum_values = data.select_dtypes(include="number").max()

    report = {
        "total_missing_values" : int(total_missing),
        "missing_values_per_column" : missing_per_column.to_dict(),
        "missing_percentage" : missing_percentage.round(2).to_dict(),
        "minimum_values" : minimum_values.to_dict(),
        "maximum_values" : maximum_values.to_dict()
    }

    return report

def detect_outliers(data,column) :
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = data[
        (data[column] < lower_bound) |
        (data[column] > upper_bound)
    ]

    return {
        "column" : column,
        "Q1" : round(float(Q1), 2),
        "Q3" : round(float(Q3), 2),
        "IQR" : round(float(IQR), 2),
        "lower_bound" : round(float(lower_bound), 2),
        "upper_bound" : round(float(upper_bound), 2),
        "outlier_count" : len(outliers),
        "outlier_values" : outliers[column].tolist()
    }

def get_target_correlations(data, target="G3"):
    numerical_data = data.select_dtypes(include="number")
    correlations = numerical_data.corr()[target]
    correlations = correlations.drop(target)
    correlations = correlations.reindex(correlations.abs().sort_values(ascending=False).index)
    return correlations.round(2).to_dict()