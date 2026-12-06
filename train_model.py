import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load Titanic dataset (public). Falls back to a small built-in sample if offline.
try:
    from sklearn.datasets import fetch_openml
    data = fetch_openml("titanic", version=1, as_frame=True, parser="auto")
    df = data.frame.copy()
except Exception:
    # Minimal fallback sample so the script still runs offline.
    df = pd.DataFrame({
        "pclass": [1,3,1,3,2,3,1,3,2,3,1,2,3,1,3,2],
        "sex": ["female","male","female","male","female","male","male","female","male","female","female","male","male","female","male","female"],
        "age": [29,22,38,26,35,28,54,2,27,14,4,58,20,39,14,55],
        "fare": [211.3,7.25,71.3,7.92,21.0,8.05,51.86,21.07,11.13,30.07,16.7,26.55,8.05,211.3,7.85,16.0],
        "survived": [1,0,1,0,1,0,0,1,1,0,1,0,0,1,0,1],
    })

# Feature engineering: keep a clear, fixed feature order.
FEATURES = ["pclass", "sex", "age", "fare"]
df = df[["pclass", "sex", "age", "fare", "survived"]].dropna()
df["sex"] = (df["sex"] == "female").astype(int)
df["survived"] = df["survived"].astype(int)

X = df[FEATURES]
y = df["survived"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

acc = accuracy_score(y_test, model.predict(X_test))
print(f"Accuracy: {acc:.3f}")
print(f"Feature order: {FEATURES}")

joblib.dump(model, "model.joblib")
print("Saved model.joblib")
