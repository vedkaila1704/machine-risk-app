"""Local risk model, trained on synthetic data."""
import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

PATH = os.path.join(os.path.dirname(__file__), "model.joblib")
VIBRATION = {"low": 0, "medium": 1, "high": 2}
LABELS = ["Low", "Medium", "High"]


def train():
    rng = np.random.default_rng(42)
    n = 3000
    t = rng.uniform(20, 120, n)
    p = rng.uniform(50, 180, n)
    v = rng.integers(0, 3, n)
    # Synthetic labelling rule: each reading adds to a score.
    score = (t > 60).astype(int) + (t > 80) + (p > 100) + (p > 140) + v
    y = np.digitize(score, [2, 4])  # 0-1 Low, 2-3 Medium, 4+ High
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(np.column_stack([t, p, v]), y)
    joblib.dump(model, PATH)
    return model


def predict(temperature, pressure, vibration):
    model = joblib.load(PATH) if os.path.exists(PATH) else train()
    row = [[temperature, pressure, VIBRATION[vibration.lower()]]]
    return LABELS[int(model.predict(row)[0])]


if __name__ == "__main__":
    train()
    print("Model saved to", PATH)
    print("Sample (85, 120, High):", predict(85, 120, "High"))
