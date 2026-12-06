import os
import onnx
from onnx import TensorProto
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENIGN_MODELS_DIR = os.path.join(BASE_DIR, "data", "models_benign")
MALICIOUS_MODELS_DIR = os.path.join(BASE_DIR, "data", "models_malicious")
FEATURES_CSV_PATH = os.path.join(BASE_DIR, "data", "features.csv")

# Standart güvenilir ONNX operatör domain beyaz listesi (Allowlist)
TRUSTED_DOMAINS = {"", "ai.onnx", "ai.onnx.ml", "ai.onnx.preview.training", "com.microsoft"}

# Kesin kural ihlali sayılan tehlikeli imzalar
DANGEROUS_KEYWORDS = [
    "exec", "shell", "powershell", "cmd", "backdoor", "payload",
    "inject", "reverse", "hook", "eval", "wget", "curl", "http://", "https://"
]


def inspect_onnx_file(file_path: str) -> dict:
    file_size = os.path.getsize(file_path)
    model = onnx.load(file_path, load_external_data=False)

    rule_alerts = []

    # 1. Opset ve Domain Analizi
    opset_domains = [op.domain for op in model.opset_import]
    non_standard_domains = [d for d in opset_domains if d not in TRUSTED_DOMAINS]

    # 2. Graf Düğümleri (Nodes) Analizi
    nodes = model.graph.node
    total_nodes = len(nodes)
    custom_op_nodes = 0
    suspicious_op_names = 0

    for node in nodes:
        if node.domain not in TRUSTED_DOMAINS:
            custom_op_nodes += 1

        op_lower = node.op_type.lower()
        if any(kw in op_lower for kw in DANGEROUS_KEYWORDS):
            suspicious_op_names += 1
            rule_alerts.append(f"Tehlikeli Operatör İmzası: '{node.op_type}' (Domain: '{node.domain}')")

    # 3. Harici Veri (External Data) ve Path Traversal Analizi
    external_tensor_count = 0
    path_traversal_count = 0
    slash_count = 0
    remote_path_flag = 0

    for tensor in model.graph.initializer:
        if tensor.data_location == TensorProto.EXTERNAL:
            external_tensor_count += 1
            for kv in tensor.external_data:
                if kv.key == "location":
                    loc = kv.value
                    slash_count += loc.count("/") + loc.count("\\")
                    if ".." in loc:
                        path_traversal_count += loc.count("..")
                        rule_alerts.append(f"Harici Veri Yolunda Path Traversal: '{loc}'")
                    if loc.startswith(("http://", "https://", "\\\\", "smb://", "ftp://")) or os.path.isabs(loc):
                        remote_path_flag = 1
                        rule_alerts.append(f"Harici Veri Yolunda Uzak/Mutlak Yol: '{loc}'")

    # 4. Metadata Analizi
    meta_props = model.metadata_props
    meta_count = len(meta_props)
    max_meta_len = max([len(m.value) for m in meta_props], default=0)
    suspicious_meta_flag = 0

    for m in meta_props:
        combined = f"{m.key} {m.value}".lower()
        if any(kw in combined for kw in DANGEROUS_KEYWORDS):
            suspicious_meta_flag = 1
            rule_alerts.append(f"Tehlikeli Metadata İmzası: '{m.key}'")

    rule_triggered = 1 if len(rule_alerts) > 0 else 0

    return {
        "file_name": os.path.basename(file_path),
        "file_size_bytes": file_size,
        "total_nodes": total_nodes,
        "total_initializers": len(model.graph.initializer),
        "input_count": len(model.graph.input),
        "output_count": len(model.graph.output),
        "opset_count": len(opset_domains),
        "non_standard_domain_count": len(non_standard_domains),
        "non_standard_domain_ratio": round(len(non_standard_domains) / max(len(opset_domains), 1), 4),
        "custom_op_node_count": custom_op_nodes,
        "custom_op_ratio": round(custom_op_nodes / max(total_nodes, 1), 4),
        "suspicious_op_name_count": suspicious_op_names,
        "external_tensor_count": external_tensor_count,
        "path_traversal_count": path_traversal_count,
        "external_slash_count": slash_count,
        "remote_path_flag": remote_path_flag,
        "meta_count": meta_count,
        "max_meta_len": max_meta_len,
        "suspicious_meta_flag": suspicious_meta_flag,
        "rule_triggered": rule_triggered,
        "rule_alert_count": len(rule_alerts),
        "rule_details": " | ".join(list(dict.fromkeys(rule_alerts))) if rule_alerts else "Kural İhlali Yok"
    }


def build_feature_dataset():
    records = []

    benign_files = sorted([f for f in os.listdir(BENIGN_MODELS_DIR) if f.endswith(".onnx")])
    print(f"[ADIM 3] {len(benign_files)} adet temiz (benign) model taranıyor...")
    for idx, fname in enumerate(benign_files):
        feat = inspect_onnx_file(os.path.join(BENIGN_MODELS_DIR, fname))
        feat["label"] = 0
        records.append(feat)

    malicious_files = sorted([f for f in os.listdir(MALICIOUS_MODELS_DIR) if f.endswith(".onnx")])
    print(f"[ADIM 3] {len(malicious_files)} adet zararlı (malicious) model taranıyor...")
    for idx, fname in enumerate(malicious_files):
        feat = inspect_onnx_file(os.path.join(MALICIOUS_MODELS_DIR, fname))
        feat["label"] = 1
        records.append(feat)

    df = pd.DataFrame(records)
    df.to_csv(FEATURES_CSV_PATH, index=False, encoding="utf-8")

    mal_df = df[df["label"] == 1]
    ben_df = df[df["label"] == 0]
    print(f"[TAMAMLANDI] Toplam {len(df)} dosya analiz edildi -> '{FEATURES_CSV_PATH}'")
    print(f" -> Kural Tabanlı Yakalanan Zararlı: {mal_df['rule_triggered'].sum()} / {len(mal_df)} (%{mal_df['rule_triggered'].mean()*100:.1f})")
    print(f" -> Kural Tabanlı Yanlış Alarm (FP): {ben_df['rule_triggered'].sum()} / {len(ben_df)}")


if __name__ == "__main__":
    build_feature_dataset()