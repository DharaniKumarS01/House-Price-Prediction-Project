import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import pickle
import os
import numpy as np
import json   # 🔥 NEW

# 🔹 Load dataset
data = pd.read_csv("dataset.csv")

# 🔹 Location mapping
location_map = {
    'Urban': 0,
    'Suburban': 1,
    'Rural': 2
}

# 🔹 Convert location
data['location'] = data['location'].map(location_map)

# 🔹 Handle missing values
if data.isnull().values.any():
    print("⚠️ Missing/invalid values found. Cleaning dataset...")
    data = data.dropna()

# 🔹 Basic sanity checks
data = data[
    (data['area'] > 0) &
    (data['bedrooms'] > 0) &
    (data['bathrooms'] > 0) &
    (data['age'] >= 0) &
    (data['price'] > 0)
]

# 🔹 Check dataset size
if len(data) < 10:
    print("⚠️ Warning: Dataset is very small. Model may not be reliable.")

# 🔹 Remove extreme outliers
data = data[
    (data['area'] < data['area'].quantile(0.99)) &
    (data['price'] < data['price'].quantile(0.99))
]

# 🔹 Features & target
X = data[['area', 'bedrooms', 'bathrooms', 'location', 'age']]
y = data['price']

# 🔹 Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =====================================================
# 🔥 MULTIPLE MODEL TRAINING
# =====================================================

lr = LinearRegression()
dt = DecisionTreeRegressor(random_state=42)
rf = RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42)

models = {
    "Linear Regression": lr,
    "Decision Tree": dt,
    "Random Forest": rf
}

best_model = None
best_score = -1
model_scores = {}   # 🔥 NEW

print("\n📊 Model Comparison:")

for name, m in models.items():
    m.fit(X_train, y_train)
    score = m.score(X_test, y_test)

    model_scores[name] = round(score, 3)   # 🔥 SAVE SCORE

    print(f"{name} R² Score:", round(score, 3))

    if score > best_score:
        best_score = score
        best_model = m
        best_model_name = name

print(f"\n🏆 Best Model Selected: {best_model_name}")

# 🔹 Use best model
model = best_model

# 🔹 Evaluation
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n📊 Final Model Evaluation:")
print("MAE:", round(mae, 2))
print("R² Score:", round(r2, 3))

# 🔹 Feature importance (only if supported)
feature_names = ['Area', 'Bedrooms', 'Bathrooms', 'Location', 'Age']

if hasattr(model, "feature_importances_"):
    importance = model.feature_importances_

    feature_importance = sorted(
        zip(feature_names, importance),
        key=lambda x: x[1],
        reverse=True
    )

    print("\n🔍 Feature Importance (Sorted):")
    for name, val in feature_importance:
        print(f"{name}: {round(val, 3)}")
else:
    print("\n⚠️ Feature importance not available for this model.")

# 🔹 Ensure model folder exists
os.makedirs("model", exist_ok=True)

# 🔥 SAVE ALL MODELS
pickle.dump(lr, open("model/lr.pkl", "wb"))
pickle.dump(dt, open("model/dt.pkl", "wb"))
pickle.dump(rf, open("model/rf.pkl", "wb"))

# 🔹 Save best model (optional)
with open("model/model.pkl", "wb") as f:
    pickle.dump(model, f)

# 🔥 SAVE SCORES (VERY IMPORTANT)
with open("model/scores.json", "w") as f:
    json.dump(model_scores, f)

print("\n✅ All models & scores saved successfully!")