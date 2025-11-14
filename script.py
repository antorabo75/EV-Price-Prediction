import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# --- 1. Configuration ---
INPUT_FILE = 'EV_cars_ready_for_ML.csv'
OUTPUT_DIR = 'out'
METRICS_FILE = os.path.join(OUTPUT_DIR, 'score.txt')
TEST_SIZE = 0.2
RANDOM_STATE = 42

print(f"--- 1. Starting Model Training Script ---")

# --- 2. Load the Dataset ---
try:
    df = pd.read_csv(INPUT_FILE)
except FileNotFoundError:
    print(f"Error: Input file not found at '{INPUT_FILE}'")
    print("Please make sure 'EV_cars_ready_for_ML.csv' is in the same directory.")
    exit()

print(f"Successfully loaded data from '{INPUT_FILE}'. Shape: {df.shape}")

# --- 3. Define Features (X) and Target (y) ---
TARGET_COL = 'Price_log'
X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]

print(f"Features (X): {list(X.columns)}")
print(f"Target (y): {TARGET_COL}")

# --- 4. Split Data into Training and Testing Sets ---
# This is our one-time split. The test set will be locked away.
X_train, X_test, y_train_log, y_test_log = train_test_split(
    X, y, 
    test_size=TEST_SIZE, 
    random_state=RANDOM_STATE
)

print(f"Split data into {1-TEST_SIZE:.0%} train and {TEST_SIZE:.0%} test.")
print(f"Training set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")

# --- 5. Define Model Pipelines (Iteration Rule) ---
# We create pipelines to bundle pre-processing (scaling) and the model.

# Baseline: Simple, fast, and interpretable
pipe_lr = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LinearRegression())
])

# Iteration 1: More complex, non-linear model
pipe_rf = Pipeline([
    ('scaler', StandardScaler()),
    ('model', RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE))
])

print("Defined two pipelines: Baseline (LinearRegression) and Iteration (RandomForest).")

# --- 6. Perform Cross-Validation ---
# We run 5-fold CV on the training data to get a robust estimate of each model's performance. We'll use R² for CV.
print("--- 6. Running 5-fold Cross-Validation on Training Data ---")

# Note: cross_val_score handles fitting and scoring internally
cv_scores_lr = cross_val_score(pipe_lr, X_train, y_train_log, cv=5, scoring='r2')
cv_scores_rf = cross_val_score(pipe_rf, X_train, y_train_log, cv=5, scoring='r2')

print(f"  Baseline (LR) CV R² Mean: {np.mean(cv_scores_lr):.4f} (Std: {np.std(cv_scores_lr):.4f})")
print(f"  Iteration (RF) CV R² Mean: {np.mean(cv_scores_rf):.4f} (Std: {np.std(cv_scores_rf):.4f})")
print("Cross-validation complete.")

# --- 7. Train Final Models ---
# Now we train our pipelines on the entire training set
print("--- 7. Training Final Models on Full Training Set ---")
pipe_lr.fit(X_train, y_train_log)
pipe_rf.fit(X_train, y_train_log)
print("Both models trained.")

# --- 8. Compute Final Metrics on Test Set ---
print("--- 8. Computing Final Metrics on Held-Out Test Set ---")

models = {
    "Baseline (LinearRegression)": pipe_lr,
    "Iteration (RandomForest)": pipe_rf
}

# We need the original test prices (not logged) to calculate Euro errors
y_test_normal = np.exp(y_test_log)

# Open the metrics file to write to
os.makedirs(OUTPUT_DIR, exist_ok=True)
with open(METRICS_FILE, 'w') as f:
    f.write("EV Price Prediction Model Comparison\n")
    f.write("="*40 + "\n\n")

    for model_name, pipeline in models.items():
        # Make predictions (in log space)
        y_pred_log = pipeline.predict(X_test)
        
        # Invert the log-transform to get real Euros
        y_pred_normal = np.exp(y_pred_log)
        
        # Calculate metrics on the normal (Euros) values
        r2 = r2_score(y_test_normal, y_pred_normal)
        mae = mean_absolute_error(y_test_normal, y_pred_normal)
        rmse = np.sqrt(mean_squared_error(y_test_normal, y_pred_normal))

        print(f"\nResults for: {model_name}")
        print(f"  R-squared (R²): {r2:.4f}")
        print(f"  Mean Absolute Error (MAE): {mae:,.2f} Euros")
        print(f"  Root Mean Squared Error (RMSE): {rmse:,.2f} Euros")
        
        # Write to file
        f.write(f"Model: {model_name}\n")
        f.write("---------------------------------\n")
        f.write(f"  R-squared (R²): {r2:.4f}\n")
        f.write(f"  Mean Absolute Error (MAE): {mae:,.2f} Euros\n")
        f.write(f"  Root Mean Squared Error (RMSE): {rmse:,.2f} Euros\n\n")

    f.write("\n--- Validation Info ---\n")
    f.write(f"Baseline (LR) 5-fold CV R² Mean (on train set): {np.mean(cv_scores_lr):.4f}\n")
    f.write(f"Iteration (RF) 5-fold CV R² Mean (on train set): {np.mean(cv_scores_rf):.4f}\n")
    f.write(f"\nTest Set Size: {X_test.shape[0]} samples\n")
    f.write(f"Random State: {RANDOM_STATE}\n")

print("\n[SUCCESS] Script finished.")
print(f"Comparison metrics have been saved to '{METRICS_FILE}'.")