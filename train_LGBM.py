import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score
from common import load_data, vectorize

X_train, X_test, y_train, y_test = load_data()
X_train_vec, X_test_vec, _ = vectorize(X_train, X_test)
TA_THRESHOLD = 0.5

modelA = LGBMClassifier(
    num_leaves=31, learning_rate=0.05, n_estimators=500, class_weight='balanced'
)
modelA.fit(X_train_vec, y_train)

y_prob = modelA.predict_proba(X_test_vec)[:,1] 
y_pred = (y_prob >= TA_THRESHOLD).astype(int)

print("\n=== Stage A Evaluation ===")
print(classification_report(y_test, y_pred))

acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy: {acc:.4f}")
print(f"F1 Score:  {f1:.4f}")

thresholds = np.arange(0.1, 0.9, 0.05)
best_thresh = TA_THRESHOLD
best_f1 = 0

for t in thresholds:
    y_pred_t = (y_prob >= t).astype(int)
    f1_t = f1_score(y_test, y_pred_t)
    if f1_t > best_f1:
        best_f1 = f1_t
        best_thresh = t

print(f"\nBest threshold for F1: {best_thresh:.2f}, F1={best_f1:.4f}")
