# train_linearsvc.py
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report
from common import load_data, vectorize
import numpy as np

X_train, X_test, y_train, y_test = load_data()
X_train_vec, X_test_vec, _ = vectorize(X_train, X_test)

model = LinearSVC(max_iter=5000, class_weight='balanced')
print("Training LinearSVC...")
model.fit(X_train_vec, y_train)
y_pred = model.predict(X_test_vec)
y_prob = model.decision_function(X_test_vec)

acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
print(f"LinearSVC Accuracy: {acc:.4f}, F1: {f1:.4f}")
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