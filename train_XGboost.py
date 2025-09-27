# train_xgboost.py
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from common import load_data, vectorize
import numpy as np

X_train, X_test, y_train, y_test = load_data()
X_train_vec, X_test_vec, _ = vectorize(X_train, X_test)

model = XGBClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    scale_pos_weight=1,
    eval_metric='logloss',
)

print("Training XGBoost...")
model.fit(X_train_vec, y_train)
y_prob = model.predict_proba(X_test_vec)[:,1]
y_pred = (y_prob >= 0.5).astype(int)

acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
print(f"XGBoost Accuracy: {acc:.4f}, F1: {f1:.4f}")
print(classification_report(y_test, y_pred))

thresholds = np.arange(0.1, 0.9, 0.05)
best_thresh = 0.5
best_f1 = 0

for t in thresholds:
    y_pred_t = (y_prob >= t).astype(int)
    f1_t = f1_score(y_test, y_pred_t)
    if f1_t > best_f1:
        best_f1 = f1_t
        best_thresh = t

print(f"\nBest threshold for F1: {best_thresh:.2f}, F1={best_f1:.4f}")