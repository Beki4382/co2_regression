import nbformat as nbf

def create_co2_regression_notebook():
    nb = nbf.v4.new_notebook()
    
    # Cell 1: Markdown - Introduction
    cell1 = nbf.v4.new_markdown_cell("""# CO₂ Emissions Regression Model

**Goal**: Predict a country's annual CO₂ emissions based on various socioeconomic and energy factors.

**Dataset**: OWID Carbon Budget (Our World in Data) - `OWID_CB.csv`

## Workflow:
1. **Data Loading & Reshaping**: Pivot the raw long-format data into a wide format suitable for ML.
2. **Exploratory Data Analysis (EDA)**: Visualize distributions, trends, and correlations.
3. **Data Cleaning**: Handle missing values, outliers, and formatting.
4. **Feature Selection**: Use correlation analysis to select the most predictive features.
5. **Data Splitting**: Create Training, Validation, and Test sets.
6. **Model Training**: Compare multiple regression algorithms.
7. **Evaluation**: Analyze performance metrics and feature importance.
""")

    # Cell 2: Code - Imports
    cell2 = nbf.v4.new_code_cell("""# Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# Plot settings
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
%matplotlib inline
""")

    # Cell 3: Markdown - Data Loading
    cell3 = nbf.v4.new_markdown_cell("""## 1. Data Loading & Reshaping

The dataset comes in a "long" format where each row is a single observation (one indicator for one country in one year). We need to pivot this to a "wide" format where each row is a country-year and columns are indicators.""")

    # Cell 4: Code - Load and Pivot Data
    cell4 = nbf.v4.new_code_cell("""# Load raw data
print("Loading data...")
# Using the path provided by the user
df_raw = pd.read_csv("/Users/mintesnotebanksirabiza/Desktop/Bereket/OWID_CB.csv")

# Select relevant columns
df_slim = df_raw[['REF_AREA', 'REF_AREA_LABEL', 'INDICATOR', 'TIME_PERIOD', 'OBS_VALUE']].copy()
df_slim.columns = ['country_code', 'country', 'indicator', 'year', 'value']

# Pivot to wide format
print("Pivoting data (this may take a moment)...")
df_wide = df_slim.pivot_table(
    index=['country_code', 'country', 'year'],
    columns='indicator',
    values='value',
    aggfunc='first'
).reset_index()

df_wide.columns.name = None
print(f"Wide data shape: {df_wide.shape}")
df_wide.head()
""")

    # Cell 5: Markdown - EDA
    cell5 = nbf.v4.new_markdown_cell("""## 2. Exploratory Data Analysis (EDA)

### 2.1 Data Distribution & Trends
We'll examine the target variable (`OWID_CB_CO2`) and its relationship with key drivers like Population and Energy.""")

    # Cell 6: Code - EDA Visualization
    cell6 = nbf.v4.new_code_cell("""# Target variable distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Raw distribution
axes[0].hist(df_wide['OWID_CB_CO2'].dropna(), bins=50, edgecolor='black', alpha=0.7)
axes[0].set_xlabel('CO₂ Emissions (Million Tonnes)')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Distribution of CO₂ Emissions')

# Log-transformed distribution
axes[1].hist(np.log1p(df_wide['OWID_CB_CO2'].dropna()), bins=50, edgecolor='black', alpha=0.7, color='orange')
axes[1].set_xlabel('Log(CO₂ Emissions)')
axes[1].set_ylabel('Frequency')
axes[1].set_title('Distribution of Log-Transformed CO₂ Emissions')

plt.tight_layout()
plt.show()

# Global Trend
global_co2 = df_wide.groupby('year')['OWID_CB_CO2'].sum().reset_index()
global_co2 = global_co2[global_co2['year'] >= 1900]

plt.figure(figsize=(12, 5))
plt.plot(global_co2['year'], global_co2['OWID_CB_CO2'], linewidth=2, color='crimson')
plt.fill_between(global_co2['year'], global_co2['OWID_CB_CO2'], alpha=0.3, color='crimson')
plt.title('Global CO₂ Emissions Trend (1900-Present)')
plt.ylabel('Total CO₂ (Million Tonnes)')
plt.grid(True, alpha=0.3)
plt.show()
""")

    # Cell 7: Markdown - Correlation Analysis & Feature Selection
    cell7 = nbf.v4.new_markdown_cell("""## 3. Feature Selection via Correlation

Instead of manually guessing features, we will:
1. Calculate the correlation of **all** numerical columns with the target (`OWID_CB_CO2`).
2. Select the top features that have the strongest relationship with CO₂ emissions.
3. Visualize these relationships.""")

    # Cell 8: Code - Correlation Calculation
    cell8 = nbf.v4.new_code_cell("""# 1. Calculate correlation with target
target = 'OWID_CB_CO2'
print("Calculating correlations...")

# Compute correlation matrix (only for numeric columns)
correlations = df_wide.corr(numeric_only=True)[target].sort_values(ascending=False)

# 2. Show top positive and negative correlations
print("\\n=== Top 10 Positively Correlated Features ===")
print(correlations.head(11).iloc[1:]) # Skip target itself

print("\\n=== Top 5 Negatively Correlated Features ===")
print(correlations.tail(5))

# 3. Select features with correlation > 0.3 (threshold)
# We exclude the target itself and any 'derivative' targets (like growth rates or future predictions)
forbidden_terms = ['CO2', 'GHG', 'Temperature', 'Share'] 
# We want input features (drivers), not alternative measures of the same thing

high_corr_features = correlations[abs(correlations) > 0.3].index.tolist()

selected_features = []
for f in high_corr_features:
    if f == target: continue
    # Keep if it's NOT a forbidden term OR if it's a fuel source (Coal/Oil/Gas/Cement are valid predictors)
    if any(term in f for term in ['COAL', 'OIL', 'GAS', 'CEMENT']):
        selected_features.append(f)
    elif not any(term in f for term in forbidden_terms):
        selected_features.append(f)

# Ensure essential features are included if available
essentials = ['OWID_CB_POPULATION', 'OWID_CB_PRIMARY_ENERGY_CONSUMPTION', 'OWID_CB_GDP']
for f in essentials:
    if f in df_wide.columns and f not in selected_features:
        selected_features.append(f)

print(f"\\nSelected {len(selected_features)} Features for Model: {selected_features}")
""")

    # Cell 9: Code - Correlation Heatmap
    cell9 = nbf.v4.new_code_cell("""# Heatmap of selected features
plt.figure(figsize=(12, 8))
sns.heatmap(df_wide[selected_features + [target]].corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap of Selected Features vs Target')
plt.tight_layout()
plt.show()
""")

    # Cell 10: Markdown - Data Cleaning
    cell10 = nbf.v4.new_markdown_cell("""## 4. Data Cleaning & Prep

Now we filter the dataset to these selected features, handle missing values, and apply log transformation.""")

    # Cell 11: Code - Final Data Prep
    cell11 = nbf.v4.new_code_cell("""# Filter Data
feature_cols = ['year'] + selected_features
# Ensure no duplicates in columns
feature_cols = list(set(feature_cols))

df_clean = df_wide[['country_code', 'country'] + feature_cols + [target]].copy()

# Drop missing targets
df_clean = df_clean.dropna(subset=[target])

# Drop rows where ALL features are missing
df_clean = df_clean.dropna(subset=feature_cols, how='all')

# Fill NaNs with 0
df_clean[feature_cols] = df_clean[feature_cols].fillna(0)

# Log Transform Target
df_clean['log_co2'] = np.log1p(df_clean[target])

print(f"Cleaned dataset size: {len(df_clean)}")
df_clean.head()
""")

    # Cell 12: Markdown - Feature Engineering
    cell12 = nbf.v4.new_markdown_cell("""## 5. Feature Engineering

- **Decade**: Group years to capture long-term eras.
- **Country Encoding**: Convert country names to numerical IDs.
- **Scaling**: Standardize numerical features to have mean=0, std=1.""")

    # Cell 13: Code - Feature Engineering
    cell13 = nbf.v4.new_code_cell("""# Create derived features
df_clean['decade'] = (df_clean['year'] // 10) * 10

# Label Encode Country
le = LabelEncoder()
df_clean['country_encoded'] = le.fit_transform(df_clean['country'])

# Final feature set
final_features = feature_cols + ['decade', 'country_encoded']

X = df_clean[final_features].copy()
y = df_clean['log_co2'].copy()

# Scale Features
scaler = StandardScaler()
numeric_features = [f for f in final_features if f != 'country_encoded']
X_scaled = X.copy()
X_scaled[numeric_features] = scaler.fit_transform(X[numeric_features])

print("Feature engineering complete.")
X_scaled.head()
""")

    # Cell 14: Markdown - Data Splitting
    cell14 = nbf.v4.new_markdown_cell("""## 6. Data Splitting

We split the data into **Train (60%)**, **Validation (20%)**, and **Test (20%)** sets.""")

    # Cell 15: Code - Splitting
    cell15 = nbf.v4.new_code_cell("""# Split: 80% Train+Val, 20% Test
X_temp, X_test, y_temp, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Split Train+Val: 75% Train, 25% Val (results in 60% Train, 20% Val of total)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)

print(f"Training:   {len(X_train)} samples")
print(f"Validation: {len(X_val)} samples")
print(f"Test:       {len(X_test)} samples")
""")

    # Cell 16: Markdown - Model Training
    cell16 = nbf.v4.new_markdown_cell("""## 7. Model Training & Comparison

We will train 5 different models and compare them based on **R² Score** and **RMSE**.""")

    # Cell 17: Code - Training
    cell17 = nbf.v4.new_code_cell("""def evaluate(model, X_tr, y_tr, X_v, y_v, name):
    model.fit(X_tr, y_tr)
    pred_tr = model.predict(X_tr)
    pred_v = model.predict(X_v)
    return {
        'Model': name,
        'Train R²': r2_score(y_tr, pred_tr),
        'Val R²': r2_score(y_v, pred_v),
        'Val RMSE': np.sqrt(mean_squared_error(y_v, pred_v)),
        'Val MAE': mean_absolute_error(y_v, pred_v)
    }, model

models = {
    'Linear Regression': LinearRegression(),
    'Ridge': Ridge(),
    'Lasso': Lasso(alpha=0.01),
    'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=20, n_jobs=-1, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
}

results = []
trained_models = {}

for name, model in models.items():
    print(f"Training {name}...")
    res, mod = evaluate(model, X_train, y_train, X_val, y_val, name)
    results.append(res)
    trained_models[name] = mod

results_df = pd.DataFrame(results)
results_df.sort_values('Val R²', ascending=False, inplace=True) # Make sure to sort in place!
results_df
""")

    # Cell 18: Code - Visualization & Best Model
    cell18 = nbf.v4.new_code_cell("""# Compare Models
plt.figure(figsize=(10, 5))
sns.barplot(data=results_df, x='Val R²', y='Model', palette='viridis')
plt.title('Model Performance (Validation R² Score)')
plt.xlim(0, 1)
plt.show()

# Best Model Analysis
best_name = results_df.iloc[0]['Model']
best_model = trained_models[best_name]
print(f"Best Model: {best_name}")

# Test Set Evaluation
y_test_pred = best_model.predict(X_test)
print(f"Test R²: {r2_score(y_test, y_test_pred):.4f}")
print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, y_test_pred)):.4f}")

# Actual vs Predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_test_pred, alpha=0.3, s=10)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual Log(CO₂)')
plt.ylabel('Predicted Log(CO₂)')
plt.title(f'Actual vs Predicted ({best_name})')
plt.show()
""")

    # Add cells to notebook
    nb.cells = [
        cell1, cell2, cell3, cell4, cell5, cell6, cell7, cell8, 
        cell9, cell10, cell11, cell12, cell13, cell14, cell15,
        cell16, cell17, cell18
    ]

    # Write to file
    output_file = 'co2_regression/co2_regression_pipeline.ipynb'
    with open(output_file, 'w') as f:
        nbf.write(nb, f)
    
    print(f"Notebook created successfully: {output_file}")

if __name__ == "__main__":
    create_co2_regression_notebook()
