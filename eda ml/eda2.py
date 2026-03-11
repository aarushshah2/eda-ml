import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the dataset
df = pd.read_csv("/Users/aarushshah/Desktop/eda ml/data.csv")

# --- THE FIX: NORMALIZE COLUMNS ---
# This strips spaces AND converts everything to lowercase so you don't get KeyErrors
df.columns = df.columns.str.strip().str.lower()

# 2. Initial Data Inspection
print("Columns found in file:", df.columns.tolist())
print("Shape:", df.shape)

# 3. Dropping Unnecessary Columns
# We use 'errors=ignore' so the code doesn't crash if the column was already dropped or missing
cols_to_drop = ['unnamed: 0', 'unnamed: 13', '9', '#@%', 'unnamed: 10'] 
df = df.drop(columns=cols_to_drop, errors='ignore')

# 4. Handling Missing Values (Imputation)
# Note: Using lowercase names now because of our normalization step above
plt.figure(figsize=(15, 5))

# Plot Family Size
plt.subplot(1, 2, 1)
if 'family size' in df.columns:
    sns.boxplot(y=df['family size'])
    plt.title('Family Size Boxplot')
    
    # Impute with Mean
    family_size_mean = int(df['family size'].mean())
    df['family size'] = df['family size'].fillna(family_size_mean)

# Plot Age
plt.subplot(1, 2, 2)
if 'age' in df.columns:
    sns.boxplot(y=df['age'])
    plt.title('Age Boxplot')
    
    # Impute with Median
    age_median = df['age'].median()
    df['age'] = df['age'].fillna(age_median)

# 5. Fixing Outliers (Capping Technique) for Age
if 'age' in df.columns:
    Q1 = df['age'].quantile(0.25)
    Q3 = df['age'].quantile(0.75)
    IQR = Q3 - Q1
    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR
    df['age'] = df['age'].clip(lower_limit, upper_limit)

# 6. Encoding Categorical Data
# First, clean the text inside the columns
categorical_cols = ['reviews', 'monthly income', 'educational qualifications', 'gender', 'marital status', 'employment status', 'output']

for col in categorical_cols:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip()

# Nominal Encoding (One-Hot)
nominal_cols = ['gender', 'marital status', 'employment status']
df = pd.get_dummies(df, columns=[c for c in nominal_cols if c in df.columns], 
                    drop_first=True, dtype='int64')

# Ordinal Encoding (Mapping)
# We use .get() to avoid errors if a specific category name is slightly different
df['reviews'] = df['reviews'].map({'Positive': 1, 'Negative': 0})

income_dict = {
    'No Income': 1, 
    'Below Rs.10000': 2, 
    '10001 to 25000': 3, 
    '25001 to 50000': 4, 
    'More than 50000': 5
}
if 'monthly income' in df.columns:
    df['monthly income'] = df['monthly income'].map(income_dict)

edu_dict = {
    'Uneducated': 1, 
    'School': 2, 
    'PhD': 3, 
    'Post Graduate': 4, 
    'Graduate': 5
}
if 'educational qualifications' in df.columns:
    df['educational qualifications'] = df['educational qualifications'].map(edu_dict)

if 'output' in df.columns:
    df['output'] = df['output'].map({'Yes': 1, 'No': 0})

# Final Cleaned Data Check
print("\n--- Final Data Check ---")
print(df.head())
print("\nMissing Values:\n", df.isnull().sum())
plt.show()