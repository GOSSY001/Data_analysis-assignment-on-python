import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Task 1: Load and Explore the Dataset
iris = load_iris(as_frame=True)
df = iris.frame

print("First 5 rows:")
print(df.head())

print("\nData types:")
print(df.dtypes)

print("\nMissing values per column:")
print(df.isnull().sum())

# Clean dataset (Iris has no missing values, but here's how you'd do it)
df_clean = df.dropna()

# Task 2: Basic Data Analysis
print("\nBasic statistics:")
print(df_clean.describe())

# Group by species and compute mean of numerical columns
df_clean['species'] = df_clean['target'].map(dict(enumerate(iris.target_names)))
group_means = df_clean.groupby('species').mean()
print("\nMean values per species:")
print(group_means)

print("\nMean sepal length per species:")
print(df_clean.groupby('species')['sepal length (cm)'].mean())

# Task 3: Data Visualization

# Line chart: sepal length trend (not time-series, but shows trend)
plt.figure(figsize=(8,4))
plt.plot(df_clean.index, df_clean['sepal length (cm)'], label='Sepal Length')
plt.title('Sepal Length Trend')
plt.xlabel('Sample Index')
plt.ylabel('Sepal Length (cm)')
plt.legend()
plt.show()

# Bar chart: average petal length per species
plt.figure(figsize=(6,4))
sns.barplot(x='species', y='petal length (cm)', data=df_clean, ci=None)
plt.title('Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Petal Length (cm)')
plt.show()

# Histogram: distribution of sepal width
plt.figure(figsize=(6,4))
plt.hist(df_clean['sepal width (cm)'], bins=15, color='skyblue', edgecolor='black')
plt.title('Distribution of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.show()

# Scatter plot: sepal length vs petal length
plt.figure(figsize=(6,4))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df_clean)
plt.title('Sepal Length vs Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend()
plt.show()

# Findings/Observations
print("\nObservations:")
print("- Setosa species has the shortest petal length on average.")
print("- Sepal width is most commonly between 2.5 and 3.5 cm.")
print("- There is a positive correlation between sepal length and petal length.")
print("- No missing values were found in the Iris dataset.")