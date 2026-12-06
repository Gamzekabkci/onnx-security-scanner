import os
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_CSV_PATH = os.path.join(BASE_DIR, "data", "features.csv")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "models_saved", "onnx_detector_bundle.pkl")

# Ham dosya boyutu (file_size_bytes) çıkarıldı; tamamen yapısal güvenlik öznitelikleri kullanılıyor
FEATURE_COLUMNS = [
    "total_nodes",
    "total_initializers",
    "opset_count",
    "non_standard_domain_count",
    "non_standard_domain_ratio",
    "custom_op_node_count",
    "custom_op_ratio",
    "suspicious_op_name_count",
    "external_tensor_count",
    "path_traversal_count",
    "external_slash_count",
    "remote_path_flag",
    "meta_count",
    "max_meta_len",
    "suspicious_meta_flag"
]


def evaluate_predictions(y_true, y_pred, title: str):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n--- {title} ---")
    print(f"Accuracy : %{acc * 100:.2f}")
    print(f"Precision: %{prec * 100:.2f}")
    print(f"Recall   : %{rec * 100:.2f}")
    print(f"F1-Score : %{f1 * 100:.2f}")
    print(f"Confusion Matrix:\n  TN={cm[0, 0]}  FP={cm[0, 1]}\n  FN={cm[1, 0]}  TP={cm[1, 1]}")


def train_and_evaluate_hybrid_detector():
    df = pd.read_csv(FEATURES_CSV_PATH)
    X = df[FEATURE_COLUMNS]
    y = df["label"].values
    rules = df["rule_triggered"].values

    X_train, X_test, y_train, y_test, _, rules_test = train_test_split(
        X, y, rules, test_size=0.20, random_state=42, stratify=y
    )

    clf = lgb.LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=4,
        num_leaves=15,
        random_state=42,
        verbose=-1
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1 = cross_val_score(clf, X_train, y_train, cv=cv, scoring="f1")
    print(f"[5-FOLD CV] Eğitim Seti Ortalama F1-Score: %{cv_f1.mean() * 100:.2f} (±%{cv_f1.std() * 100:.2f})")

    clf.fit(X_train, y_train)

    evaluate_predictions(y_test, rules_test, "1. YÖNTEM: SADECE KURAL TABANLI TARAMA")

    ml_probs = clf.predict_proba(X_test)[:, 1]
    ml_preds = (ml_probs >= 0.50).astype(int)
    evaluate_predictions(y_test, ml_preds, "2. YÖNTEM: SADECE MAKİNE ÖĞRENMESİ (LightGBM)")

    hybrid_preds = np.where((rules_test == 1) | (ml_probs >= 0.50), 1, 0)
    evaluate_predictions(y_test, hybrid_preds, "3. YÖNTEM: HİBRİT TESPİT SİSTEMİ (KURAL + ML)")

    importances = pd.Series(clf.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)
    print("\n--- EN BELİRLEYİCİ YAPISAL ÖZNİTELİKLER (Feature Importance) ---")
    for feat, score in importances.head(7).items():
        print(f"  * {feat:<26}: {score}")

    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    joblib.dump({"model": clf, "feature_columns": FEATURE_COLUMNS, "threshold": 0.50}, MODEL_SAVE_PATH)
    print(f"\n[TAMAMLANDI] Hibrit tespit paketi güncellendi -> '{MODEL_SAVE_PATH}'")


if __name__ == "__main__":
    train_and_evaluate_hybrid_detector()