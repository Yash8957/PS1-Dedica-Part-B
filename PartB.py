# This script prototypes a machine learning solution for a Safe & Smart Public Transportation system.
# It demonstrates how to use predictive analytics to anticipate delays and identify risk-prone routes.

# --- Import necessary libraries ---
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, classification_report, accuracy_score
import urllib.error

print("Required libraries imported successfully.")

# --- 1. Load a real-world dataset from a public URL ---
# To use real data, uncomment the line below and replace the placeholder URL.
# Ensure the CSV file is accessible and has features relevant to delays and safety.
# For example: a dataset with columns like 'RouteID', 'TripStartTime', 'WeatherCondition', etc.
#
# try:
#     df = pd.read_csv('https://data.cityofnewyork.us/api/views/6sfi-9k3c/rows.csv?accessType=DOWNLOAD')
#     print("Dataset loaded from URL successfully.")
# except urllib.error.HTTPError as e:
#     print(f"Error loading data from URL: {e.code} - {e.reason}.")
#     print("Reverting to a simulated dataset for demonstration.")

# --- Simulated Dataset for Demonstration ---
# This section provides a working example with simulated data.
# If you successfully load a real dataset, you can comment out this block.
np.random.seed(42)  # for reproducibility

n_samples = 5000
data = {
    'route_id': np.random.randint(1, 101, size=n_samples),
    'time_of_day_hour': np.random.randint(5, 24, size=n_samples),  # 5 AM to 11 PM
    'day_of_week': np.random.choice(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'], size=n_samples),
    'traffic_level': np.random.choice(['low', 'medium', 'high', 'very_high'], size=n_samples, p=[0.4, 0.3, 0.2, 0.1]),
    'weather_condition': np.random.choice(['sunny', 'rainy', 'cloudy', 'foggy'], size=n_samples, p=[0.5, 0.25, 0.15, 0.1]),
    'passenger_count': np.random.poisson(lam=30, size=n_samples) + np.random.randint(0, 50, size=n_samples),
}

df = pd.DataFrame(data)

# Simulate target variables: delay and risk score.
# These are generated with some noise to make the data more realistic.
df['delay_in_minutes'] = (
    0.5 * (df['traffic_level'].map({'low': 1, 'medium': 2, 'high': 4, 'very_high': 8})) +
    0.3 * (df['weather_condition'].map({'sunny': 0, 'cloudy': 1, 'rainy': 3, 'foggy': 5})) +
    0.1 * (df['passenger_count'] / 10) +
    np.random.normal(0, 2, n_samples)  # Add random noise
)
df['delay_in_minutes'] = np.maximum(0, df['delay_in_minutes']).round(1)

# Risk level is influenced by time of day, passenger count, and route_id.
def assign_risk_level(row):
    if (row['time_of_day_hour'] > 20 and row['time_of_day_hour'] < 24) or (row['passenger_count'] > 60):
        return 'high'
    elif (row['time_of_day_hour'] > 17 and row['time_of_day_hour'] <= 20) or (row['passenger_count'] > 40):
        return 'medium'
    else:
        return 'low'

df['risk_level'] = df.apply(assign_risk_level, axis=1)

print("Simulated dataset created successfully with", len(df), "entries.")
print(df.head())

# --- 2. Data Preprocessing for Machine Learning Models ---
# Identify categorical and numerical features.
# You will need to adjust these lists to match the column names in your new dataset.
categorical_features = ['day_of_week', 'traffic_level', 'weather_condition']
numerical_features = ['time_of_day_hour', 'passenger_count', 'route_id']

# Create a preprocessor pipeline using ColumnTransformer for one-hot encoding.
preprocessor = ColumnTransformer(
    transformers=[
        ('onehot', OneHotEncoder(handle_unknown='ignore'), categorical_features)],
    remainder='passthrough'  # Keep numerical features as they are
)

# --- 3. Model 1: Predictive Model for Delays (Regression) ---
print("\n--- Training Predictive Delay Model (Random Forest Regressor) ---")
# Adjust these columns to match your dataset's target and features
X_delay = df.drop(columns=['delay_in_minutes', 'risk_level'])
y_delay = df['delay_in_minutes']

# Create a pipeline for the regression model
delay_model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# Split the data
X_train_delay, X_test_delay, y_train_delay, y_test_delay = train_test_split(X_delay, y_delay, test_size=0.2, random_state=42)

# Train the model
delay_model_pipeline.fit(X_train_delay, y_train_delay)

# Evaluate the model
y_pred_delay = delay_model_pipeline.predict(X_test_delay)
mae = mean_absolute_error(y_test_delay, y_pred_delay)
print(f"Mean Absolute Error (MAE) for Delay Prediction: {mae:.2f} minutes")

# --- 4. Model 2: Predictive Model for Risk-Prone Routes (Classification) ---
print("\n--- Training Risk-Prone Route Model (Random Forest Classifier) ---")
# Adjust these columns to match your dataset's target and features
X_risk = df.drop(columns=['risk_level', 'delay_in_minutes'])
y_risk = df['risk_level']

# Encode the target variable (risk_level) to numerical labels for the classifier.
le = LabelEncoder()
y_risk_encoded = le.fit_transform(y_risk)
class_names = le.classes_
print("Risk categories:", class_names)

# Create a pipeline for the classification model
risk_model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

# Split the data
X_train_risk, X_test_risk, y_train_risk, y_test_risk = train_test_split(X_risk, y_risk_encoded, test_size=0.2, random_state=42)

# Train the model
risk_model_pipeline.fit(X_train_risk, y_train_risk)

# Evaluate the model
y_pred_risk = risk_model_pipeline.predict(X_test_risk)
accuracy = accuracy_score(y_test_risk, y_pred_risk)
report = classification_report(y_test_risk, y_pred_risk, target_names=class_names)
print(f"Accuracy for Risk Prediction: {accuracy:.2f}")
print("\nClassification Report:\n", report)

# --- 5. Example of making a new prediction ---
print("\n--- Making a Prediction for a New Route ---")

new_data_point = pd.DataFrame({
    'route_id': [99],
    'time_of_day_hour': [21],  # Late night, might be high risk
    'day_of_week': ['Friday'],
    'traffic_level': ['very_high'],
    'weather_condition': ['rainy'],
    'passenger_count': [80] # High passenger count
})

# Predict delay for the new data point
predicted_delay = delay_model_pipeline.predict(new_data_point)[0]
print(f"Predicted Delay for the new data point: {predicted_delay:.2f} minutes")

# Predict risk level for the new data point
predicted_risk_encoded = risk_model_pipeline.predict(new_data_point)[0]
predicted_risk_level = le.inverse_transform([predicted_risk_encoded])[0]
print(f"Predicted Risk Level for the new data point: {predicted_risk_level}")

print("\nScript finished.")
