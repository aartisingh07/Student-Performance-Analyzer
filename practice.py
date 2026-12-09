import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("student-mat.csv", sep=";")
# print(data)
# print(data.head())
# print(data.tail())
# print(data.shape)
# print(data.columns)
# print(data.info())
# print(data.describe())

# print(data.isnull().sum())
# print(data.duplicated().sum())
# print(data["sex"].value_counts())
# print(data["school"].value_counts())
# print(data["studytime"].value_counts())
# print(data["Mjob"].value_counts())

# print(data["G3"])
# print(data[["studytime", "absences", "G1", "G2", "G3"]])
# print(data[data["G3"] >= 15])
# print(data[data["G3"] < 10])
# print(data[data["studytime"] >= 3])
# print(data[data["absences"] > 10])

# print(data.loc[0])
# print(data.loc[0:4, ["sex", "studytime", "G3"]])
# print(data.iloc[0])
# print(data.iloc[0:5, 0:5])

# result = data.groupby("studytime")["G3"].agg(["mean","max","min","count","median"])
# print(result)

# res = data.groupby("school")["G3"].agg(["mean", "max", "min", "count"])
# print(res)

# re = data.groupby(["sex", "studytime"])["G3"].mean()
# print(re)

#BAR CHART of STUDY TIME vs AVERAGE FINAL GRADES
# avg_grades = data.groupby("studytime")["G3"].mean()
# plt.bar(avg_grades.index, avg_grades.values)
# plt.xlabel("Study time category")
# plt.ylabel("Average Final Grades")
# plt.title("Study Time vs Average Final Grades")
# plt.show()

#HISTOGRAM
# plt.hist(data["G3"], bins=5, edgecolor="black")
# plt.xlabel("Final Grade")
# plt.ylabel("Number of Students")
# plt.title("Distribution of Students' Final Grades")
# plt.show()

#Scatter Plot
# plt.scatter(data["absences"], data["G3"])
# plt.xlabel("Number of Absences")
# plt.ylabel("Final Grade")
# plt.title("Absences vs Final Grades")
# plt.show()

# average_grades = [data["G1"].mean(),data["G2"].mean(),data["G3"].mean()]
# periods = ["G1", "G2", "G3"]
# plt.plot(periods, average_grades, marker="o")
# plt.xlabel("Examination Period")
# plt.ylabel("Average Grade")
# plt.title("Average Grade Progression")
# plt.show()

correlation = data.corr(numeric_only=True)

# Create heatmap
# plt.figure(figsize=(14, 10))

# sns.heatmap(
#     correlation,
#     annot=True,
#     cmap="coolwarm",
#     fmt=".2f",
#     linewidths=0.5,
#     vmin=-1,
#     vmax=1,
#     center=0
# )

# plt.title("Correlation Heatmap - Student Performance")
# plt.show()


