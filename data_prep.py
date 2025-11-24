Python 3.10.10 (tags/v3.10.10:aad5f6a, Feb  7 2023, 17:20:36) [MSC v.1929 64 bit (AMD64)] on win32
Type "help", "copyright", "credits" or "license()" for more information.
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Create a sample dataset (simulating a real-world scenario)
data = {
    'Age': [25, 30, 35, 40, 45, 50, 55, 60, 150, np.nan, 28, 32, 45, 50, np.nan],
    'Salary': [50000, 60000, 75000, 80000, 90000, 100000, 110000, 120000, 5000, np.nan, 55000, 62000, 85000, 95000, np.nan],
    'City': ['New York', 'London', 'Paris', 'New York', 'London', 'Paris', 'New York', 'London', 'Paris', 'New York', 'London', 'Paris', 'New York', 'London', 'Paris'],
    'Experience': [1, 5, 10, 15, 20, 25, 30, 35, 0, 2, 4, 6, 9, 12, 16],
    'Target': [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0] # A hypothetical target variable
}
df = pd.DataFrame(data)
print("Original DataFrame:")
print(df)
print("\nDataFrame Info:")
df.info()

# 2. Visualize the data to identify issues (outliers, distributions)
plt.figure(figsize=(10, 5))
sns.boxplot(data=df[['Age', 'Salary', 'Experience']])
plt.title('Boxplot of Numerical Features (Before Cleaning)')
plt.show()

# 3. Define preprocessing steps using Scikit-learn pipelines
# Define which columns are numerical and which are categorical
numerical_features = ['Age', 'Salary', 'Experience']
categorical_features = ['City']

# Pipeline for numerical features:
# 1. Impute missing values with the median
# 2. Scale features using StandardScaler
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Pipeline for categorical features:
# 1. Impute missing values with a constant (if any)
# 2. One-hot encode the data
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
...     ('onehot', OneHotEncoder(handle_unknown='ignore'))
... ])
... 
... # Use ColumnTransformer to apply the transformers to the correct columns
... preprocessor = ColumnTransformer(
...     transformers=[
...         ('num', numerical_transformer, numerical_features),
...         ('cat', categorical_transformer, categorical_features)
...     ])
... 
... # 4. Outlier Removal (using a simple z-score or manual approach on the original data first)
... # For this example, we manually cap extreme values (e.g., Age 150) before the main pipeline.
... df['Age'] = df['Age'].apply(lambda x: x if x < 100 else np.nan)
... df['Salary'] = df['Salary'].apply(lambda x: x if x > 10000 else np.nan)
... print("\nDataFrame after manual outlier capping:")
... print(df)
... 
... # 5. Apply the preprocessing pipeline
... # Split the data into features (X) and target (y)
... X = df.drop('Target', axis=1)
... y = df['Target']
... 
... # Fit and transform the data
... X_processed = preprocessor.fit_transform(X)
... 
... print("\nProcessed Data Shape:", X_processed.shape)
... print("Example of processed data (NumPy array):")
... print(X_processed[:5])
... 
... # Get feature names after one-hot encoding for better interpretation
... encoded_feature_names = numerical_features + list(preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(categorical_features))
... 
... # Convert processed NumPy array back to a Pandas DataFrame for final use
... df_processed = pd.DataFrame(X_processed, columns=encoded_feature_names)
... print("\nProcessed DataFrame (ready for ML model):")
... print(df_processed.head())
... 
... # 6. Final Visualization (after scaling, data looks centered around 0)
... df_processed[numerical_features].boxplot()
... plt.title('Boxplot of Numerical Features (After Preprocessing and Scaling)')
... plt.show()
