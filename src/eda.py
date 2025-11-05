#  IMPORTS
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns




# load data
train = pd.read_csv("data/train.csv")
test = pd .read_csv("data/test.csv")

# Basic preview
print("Train data:")
print(train.head())

print("\nTest data:")
print(test.head())

# Info about data
print("\nTrain info:")
print(train.info())

print("\nTest info:")
print(test.info())

print("\nTrain describe:")
print(train.describe())


# Target Distribution
print("\nTarget value counts:")
print(train['target'].value_counts())

plt.figure()
train["target"].value_counts().plot(kind="bar")
plt.title("Target Distribution")
plt.xlabel("Target")
plt.ylabel("Count")
plt.show()

# Missing values (bar plot)
print("\nMissing values per column:")
print(train.isna().sum())

missing = train.isna().sum().sort_values(ascending=False)

plt.figure(figsize=(10,5))
missing.plot(kind="bar")
plt.title("Missing Values per Column")
plt.ylabel("Count")
plt.show()

# Numerical features distributions (Histogram)
num_cols = train.select_dtypes(include=["int64", "float64"]).columns

train[num_cols].hist(figsize=(12, 10))
plt.suptitle("Numeric Feature Distributions")
plt.show()

# Correlation heatmap (numeric only)
plt.figure(figsize=(12, 8))
sns.heatmap(train.corr(numeric_only=True), annot=False, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()


# Cardinality (bar plot)
print("\nUnique values per column:")
print(train.nunique())

card = train.nunique().sort_values()

plt.figure(figsize=(10, 6))
card.plot(kind="bar")
plt.title("Cardinality per Feature")
plt.ylabel("Unique Count")
plt.show()


