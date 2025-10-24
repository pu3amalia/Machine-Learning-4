# modelingpertemuan5.py
# Lembar Kerja Pertemuan 5 — full pipeline (train/val/test), CV, GridSearch, evaluation, save model

import pandas as pd
import numpy as np

# ---- Langkah 0: prasyarat (pastikan sudah install scikit-learn, pandas, matplotlib, joblib) ----

# ---- Langkah 1: Muat data (Pilihan A) ----
from sklearn.model_selection import train_test_split

df = pd.read_csv("processed_kelulusan.csv")  # sesuaikan nama file jika beda
X = df.drop("Lulus", axis=1)
y = df["Lulus"]

# split: 70% train, 15% val, 15% test (stratified)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)

print("Shapes -> Train:", X_train.shape, "Val:", X_val.shape, "Test:", X_test.shape)

# ---- Langkah 2: Pipeline & Baseline Random Forest ----
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report

# pilih kolom numerik (aman)
num_cols = X_train.select_dtypes(include=["float64", "int64"]).columns
if len(num_cols) == 0:
    num_cols = X_train.columns  # fallback

pre = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler())
    ]), list(num_cols)),
], remainder="drop")

rf = RandomForestClassifier(
    n_estimators=300, max_features="sqrt",
    class_weight="balanced", random_state=42
)

pipe = Pipeline([("pre", pre), ("clf", rf)])
pipe.fit(X_train, y_train)

y_val_pred = pipe.predict(X_val)
print("\n=== Baseline RF ===")
print("Baseline RF — F1(val):", f1_score(y_val, y_val_pred, average="macro"))
print(classification_report(y_val, y_val_pred, digits=3))

# ---- Langkah 3: Validasi Silang (di training set) ----
from sklearn.model_selection import StratifiedKFold, cross_val_score

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(pipe, X_train, y_train, cv=skf, scoring="f1_macro", n_jobs=-1)
print("CV F1-macro (train):", scores.mean(), "±", scores.std())

# ---- Langkah 4: Tuning Ringkas (GridSearch) ----
from sklearn.model_selection import GridSearchCV

param = {
  "clf__max_depth": [None, 12, 20, 30],
  "clf__min_samples_split": [2, 5, 10]
}

gs = GridSearchCV(pipe, param_grid=param, cv=skf,
                  scoring="f1_macro", n_jobs=-1, verbose=1)
gs.fit(X_train, y_train)

print("\n=== GridSearchCV Result ===")
print("Best params:", gs.best_params_)
best_model = gs.best_estimator_
y_val_best = best_model.predict(X_val)
print("Best RF — F1(val):", f1_score(y_val, y_val_best, average="macro"))
print(classification_report(y_val, y_val_best, digits=3))

# ---- Langkah 5: Evaluasi Akhir (Test Set) ----
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve
import matplotlib.pyplot as plt

final_model = best_model  # atau pilih pipe kalau baseline lebih baik
y_test_pred = final_model.predict(X_test)

print("\n=== Evaluasi Akhir (Test Set) ===")
print("F1(test):", f1_score(y_test, y_test_pred, average="macro"))
print(classification_report(y_test, y_test_pred, digits=3))
print("Confusion Matrix (test):")
print(confusion_matrix(y_test, y_test_pred))

# ROC-AUC dan ROC/PR curves (jika ada predict_proba)
if hasattr(final_model, "predict_proba"):
    try:
        y_test_proba = final_model.predict_proba(X_test)[:, 1]
        try:
            print("ROC-AUC(test):", roc_auc_score(y_test, y_test_proba))
        except Exception:
            print("ROC-AUC gagal dihitung (kemungkinan label imbalance kecil).")
        # ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_test_proba)
        plt.figure(); plt.plot(fpr, tpr); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC (test)")
        plt.tight_layout(); plt.savefig("roc_test.png", dpi=120)
        # PR curve
        prec, rec, _ = precision_recall_curve(y_test, y_test_proba)
        plt.figure(); plt.plot(rec, prec); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("PR Curve (test)")
        plt.tight_layout(); plt.savefig("pr_test.png", dpi=120)
        print("ROC/PR images saved: roc_test.png, pr_test.png")
    except Exception as e:
        print("Error saat membuat ROC/PR:", e)

# ---- Langkah 6: Pentingnya fitur (feature importance) ----
print("\n=== Feature importance (native RandomForest) ===")
try:
    imp = final_model.named_steps["clf"].feature_importances_
    # get feature names after preprocessing
    try:
        fn = final_model.named_steps["pre"].get_feature_names_out()
    except Exception:
        # fallback: use original numeric columns
        fn = list(num_cols)
    top = sorted(zip(fn, imp), key=lambda x: x[1], reverse=True)
    for name, val in top:
        print(f"{name}: {val:.4f}")
except Exception as e:
    print("Feature importance tidak tersedia:", e)

# ---- Langkah 7: Simpan model ----
import joblib
joblib.dump(final_model, "rf_model.pkl")
print("\nModel disimpan sebagai rf_model.pkl")

# ---- Langkah 8: Cek inference lokal (contoh input) ----
print("\n=== Cek inference lokal (contoh) ===")
sample = pd.DataFrame([{
  "IPK": 3.4,
  "Jumlah_Absensi": 4,
  "Waktu_Belajar_Jam": 7,
  "Rasio_Absensi": 4/14,
  "IPK_x_Study": 3.4*7
}])
pred = final_model.predict(sample)[0]
proba = final_model.predict_proba(sample)[:,1][0] if hasattr(final_model, "predict_proba") else None
print("Sample prediksi:", int(pred), "Prob:", proba)
