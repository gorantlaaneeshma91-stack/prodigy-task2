import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("outputs", exist_ok=True)
df = pd.read_csv("train.csv")  

print("Before Cleaning:\n", df.isnull().sum())

df['Age'].fillna(df['Age'].mean(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df['Fare'].fillna(df['Fare'].mean(), inplace=True)

df.drop(['Cabin'], axis=1, inplace=True)
print("After Cleaning:\n", df.isnull().sum())

plt.figure()
sns.countplot(x='Survived', data=df)
plt.title("Survival Count")
plt.savefig("outputs/survival_count.png")
plt.close()

plt.figure()
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Survival by Gender")
plt.savefig("outputs/survival_gender.png")
plt.close()

plt.figure()
sns.histplot(df['Age'], kde=True)
plt.title("Age Distribution")
plt.savefig("outputs/age_distribution.png")
plt.close()

plt.figure()
sns.histplot(df['Fare'], kde=True)
plt.title("Fare Distribution")
plt.savefig("outputs/fare_distribution.png")
plt.close()

plt.figure()
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Correlation Heatmap")
plt.savefig("outputs/heatmap.png")
plt.close()

plt.figure()
sns.scatterplot(x='Age', y='Fare', hue='Survived', data=df)
plt.title("Age vs Fare")
plt.savefig("outputs/age_fare.png")
plt.close()

print("✅ All outputs saved in 'outputs' folder")
