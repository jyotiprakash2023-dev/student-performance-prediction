import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset relative to this project
base_dir = Path(__file__).resolve().parent.parent
data_path = base_dir / "dataset" / "student-mat.csv"
model_dir = base_dir / "models"
model_path = model_dir / "student_model.pkl"

data = pd.read_csv(data_path, sep=";")

# Select input features
X = data[["studytime", "failures", "absences", "G1", "G2"]]

# Target value
y = data["G3"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("Model Training Completed!")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 2))

# Save trained model
model_dir.mkdir(parents=True, exist_ok=True)
joblib.dump(model, model_path)

print("Model saved successfully!")