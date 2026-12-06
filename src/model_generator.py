import os
import warnings
import numpy as np
import pandas as pd
from onnx import helper, TensorProto
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from skl2onnx import to_onnx

warnings.filterwarnings("ignore", category=ConvergenceWarning)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw_iot")
BENIGN_MODELS_DIR = os.path.join(BASE_DIR, "data", "models_benign")


def load_real_iot_data(max_rows=150000):
    csv_files = [f for f in os.listdir(RAW_DATA_DIR) if f.endswith(".csv")]
    if not csv_files:
        raise FileNotFoundError(f"'{RAW_DATA_DIR}' klasöründe CSV dosyası bulunamadı!")

    file_path = os.path.join(RAW_DATA_DIR, csv_files[0])
    print(f"[BİLGİ] CIC-IoT2023 veri seti yükleniyor ({max_rows} satır): {file_path}")

    df = pd.read_csv(file_path, nrows=max_rows)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    label_col = "label" if "label" in df.columns else df.columns[-1]
    class_counts = df[label_col].value_counts()
    df = df[df[label_col].isin(class_counts[class_counts >= 20].index)]

    feature_df = df.drop(columns=[label_col]).select_dtypes(include=[np.number])
    X = feature_df.values.astype(np.float32)
    y = df[label_col].astype("category").cat.codes.values

    print(f"[BİLGİ] Havuz hazır -> Toplam Satır: {X.shape[0]}, Öznitelik: {X.shape[1]}, Sınıf: {len(np.unique(y))}")
    return X, y


def generate_benign_models(total_models=5000):
    os.makedirs(BENIGN_MODELS_DIR, exist_ok=True)
    for f in os.listdir(BENIGN_MODELS_DIR):
        if f.endswith(".onnx"):
            os.remove(os.path.join(BENIGN_MODELS_DIR, f))

    X_pool, y_pool = load_real_iot_data(max_rows=150000)
    print(f"[ADIM 1] {total_models} adet gerçekçi temiz (benign) ONNX dosyası üretiliyor...")

    benign_safe_paths = [
        "weights_shard_0.bin",
        "shards/layer_weights_01.bin",
        "assets/tensors/model_params.dat",
        "models/cache/embeddings_v1.bin"
    ]
    benign_legit_custom_domains = [
        ("org.pytorch.aten", "AtenLinearAccel"),
        ("com.nvidia.tensorrt", "TrtFusedGemm"),
        ("custom.dsp.filter", "SignalNormOp")
    ]

    for idx in range(total_models):
        rng = np.random.RandomState(idx)
        sample_indices = rng.choice(len(X_pool), size=min(1200, len(X_pool)), replace=False)
        X_sub, y_sub = X_pool[sample_indices], y_pool[sample_indices]

        unique, counts = np.unique(y_sub, return_counts=True)
        valid = unique[counts >= 2]
        mask = np.isin(y_sub, valid)
        X_sub, y_sub = X_sub[mask], y_sub[mask]

        X_train, _, y_train, _ = train_test_split(X_sub, y_sub, test_size=0.3, random_state=idx, stratify=y_sub)

        model_type = idx % 4
        if model_type == 0:
            clf = DecisionTreeClassifier(max_depth=3 + (idx % 8), random_state=idx)
            name = f"iot_dt_{idx:04d}.onnx"
        elif model_type == 1:
            clf = RandomForestClassifier(n_estimators=3 + (idx % 12), max_depth=4 + (idx % 4), random_state=idx)
            name = f"iot_rf_{idx:04d}.onnx"
        elif model_type == 2:
            clf = Pipeline([
                ("scaler", StandardScaler()),
                ("mlp", MLPClassifier(hidden_layer_sizes=(12 + (idx % 20), 8), max_iter=20, random_state=idx))
            ])
            name = f"iot_mlp_{idx:04d}.onnx"
        else:
            clf = Pipeline([
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(max_iter=120, random_state=idx))
            ])
            name = f"iot_lr_{idx:04d}.onnx"

        clf.fit(X_train, y_train)
        onnx_model = to_onnx(clf, X_train[:1], options={id(clf): {"zipmap": False}})

        # 1. Meşru metadata
        meta = onnx_model.metadata_props.add()
        meta.key = "model_description"
        meta.value = ("CIC-IoT2023 Network Intrusion Detection Model - Edge Telemetry " * (1 + (idx % 5)))

        # 2. Temiz modellerin %25'ine güvenli alt klasörlü external_data ekle
        if idx % 4 == 0:
            ext_tensor = TensorProto()
            ext_tensor.name = f"benign_weights_{idx}"
            ext_tensor.data_type = TensorProto.FLOAT
            ext_tensor.dims.extend([4, 4])
            ext_tensor.data_location = TensorProto.EXTERNAL
            kv = ext_tensor.external_data.add()
            kv.key = "location"
            kv.value = benign_safe_paths[idx % len(benign_safe_paths)]
            onnx_model.graph.initializer.append(ext_tensor)

        # 3. Temiz modellerin %8'ine MEŞRU üçüncü parti hızlandırıcı custom domain & düğüm ekle (Gerçekçi FP sınırı!)
        if idx % 12 == 0 and onnx_model.graph.input:
            legit_dom, legit_op = benign_legit_custom_domains[idx % len(benign_legit_custom_domains)]
            opset = onnx_model.opset_import.add()
            opset.domain = legit_dom
            opset.version = 1
            node = helper.make_node(
                op_type=legit_op,
                inputs=[onnx_model.graph.input[0].name],
                outputs=[f"accel_cache_{idx}"],
                domain=legit_dom
            )
            onnx_model.graph.node.append(node)

        with open(os.path.join(BENIGN_MODELS_DIR, name), "wb") as f:
            f.write(onnx_model.SerializeToString())

        if (idx + 1) % 1000 == 0:
            print(f"  -> {idx + 1} / {total_models} temiz model üretildi...")

    print(f"[TAMAMLANDI] Toplam {total_models} temiz model kaydedildi.")


if __name__ == "__main__":
    generate_benign_models(total_models=5000)