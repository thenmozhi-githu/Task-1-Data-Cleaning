import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = sns.load_dataset('titanic')

print("First 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

df['age'] = df['age'].fillna(df['age'].median())
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
df['embark_town'] = df['embark_town'].fillna(df['embark_town'].mode()[0])
df['deck'] = df['deck'].cat.add_categories(['Unknown'])
df['deck'] = df['deck'].fillna('Unknown')

df = df.drop_duplicates()

df = pd.get_dummies(df, drop_first=True, dtype=int)

plt.figure(figsize=(8,4))
sns.boxplot(x=df['age'])
plt.title("Outlier Detection")
plt.show()
for col in ['age', 'fare']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df = df[(df[col] >= lower) & (df[col] <= upper)]

for col in df.select_dtypes(include=np.number).columns:
    if df[col].std() != 0:
        df[col] = (df[col] - df[col].mean()) / df[col].std()

df.to_csv('cleaned_titanic.csv', index=False)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nFinal Cleaned Dataset:")
print(df.head())

print("\nData Cleaning and Preprocessing Completed Successfully!")

