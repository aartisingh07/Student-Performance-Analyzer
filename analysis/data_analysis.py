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