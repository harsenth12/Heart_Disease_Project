import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("dataset_heart.csv")

# Rename target column
data = data.rename(columns={"heart disease": "target"})

# Convert 1,2 → 0,1
data["target"] = data["target"].replace({1:0, 2:1})

# Features & Target
X = data.drop("target", axis=1)
y = data["target"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Accuracy
pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)
print("Model Accuracy:", acc)

# Save model
pickle.dump(model, open("model.pkl", "wb"))
print("Model saved successfully!")