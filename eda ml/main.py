import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# 1. Load dataset

df = pd.read_csv("data.csv")


# 2. Clean dataset

df = df.drop(columns=["Unnamed: 0","Unnamed: 13","9","#@%"], errors="ignore")

print("\nFirst 5 rows")
print(df.head())

print("\nDataset Info")
print(df.info())

print("\nSummary Statistics")
print(df.describe())

print("\nMissing Values")
print(df.isnull().sum())



# 3. Age Distribution

plt.figure()
sns.histplot(df["Age"], bins=20, kde=True)
plt.title("Age Distribution")
plt.show()



# 4. Gender Distribution

plt.figure()
sns.countplot(x="Gender", data=df)
plt.title("Gender Distribution")
plt.show()



# 5. Order Status

plt.figure()
sns.countplot(x="order_status", data=df)
plt.title("Order Status")
plt.show()



# 6. Monthly Income

plt.figure(figsize=(8,5))
sns.countplot(x="Monthly Income", data=df)
plt.xticks(rotation=45)
plt.title("Monthly Income Distribution")
plt.show()



# 7. Age vs Reviews

plt.figure()
sns.scatterplot(x="Age", y="Reviews", data=df)
plt.title("Age vs Reviews")
plt.show()



# 8. Family Size Distribution

plt.figure()
sns.countplot(x="Family size", data=df)
plt.title("Family Size Distribution")
plt.show()



# 9. Employment Status

plt.figure(figsize=(8,5))
sns.countplot(x="employment_status", data=df)
plt.xticks(rotation=45)
plt.title("Employment Status")
plt.show()


# 10. Education Distribution
plt.figure(figsize=(8,5))
sns.countplot(x="Educational Qualifications", data=df)
plt.xticks(rotation=45)
plt.title("Education Distribution")
plt.show()


# 11. Boxplot (Age Outliers)
plt.figure()
sns.boxplot(x=df["Age"])
plt.title("Age Outliers")
plt.show()


# 12. Location Scatter
plt.figure()
plt.scatter(df["latitude"], df["longitude"])
plt.xlabel("Latitude")
plt.ylabel("Longitude")
plt.title("Customer Location Distribution")
plt.show()



# 13. Correlation Heatmap

numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(10,6))
corr = numeric_df.corr()

sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()



# 14. Age vs Income

plt.figure(figsize=(10,6))
sns.boxplot(x="Monthly Income", y="Age", data=df)

plt.xticks(rotation=45)
plt.title("Age vs Income")
plt.show()



# 15. Violin Plot

plt.figure(figsize=(8,6))
sns.violinplot(x="Gender", y="Age", data=df)

plt.title("Age Distribution by Gender")
plt.show()


# 16. Average Reviews by Income
plt.figure(figsize=(10,6))
sns.barplot(x="Monthly Income", y="Reviews", data=df)

plt.xticks(rotation=45)
plt.title("Average Reviews by Income")
plt.show()


# 17. Order Status by Gender
plt.figure(figsize=(8,6))
sns.countplot(x="order_status", hue="Gender", data=df)

plt.title("Order Status by Gender")
plt.show()


# 18. Pair Plot
sns.pairplot(df[["Age","Reviews","Family size","latitude","longitude"]])
plt.show()


print("\nEDA Completed Successfully")