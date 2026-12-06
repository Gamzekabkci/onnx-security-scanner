import os
import random
import onnx
from onnx import helper, TensorProto

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENIGN_MODELS_DIR = os.path.join(BASE_DIR, "data", "models_benign")
MALICIOUS_MODELS_DIR = os.path.join(BASE_DIR, "data", "models_malicious")


def inject_custom_operator(model: onnx.ModelProto, seed: int) -> onnx.ModelProto:
    """Senaryo 1: Açık zararlı Custom Operator & Domain enjeksiyonu"""
    random.seed(seed)
    suspicious_domains = [
        ("com.attacker.runtime", "ExecutePayload"),
        ("org.custom.native", "ReverseShellOp"),
        ("io.untrusted.ops", "LoadDynamicLibrary"),
        ("custom.backdoor", "MemoryInject")
    ]
    domain, op_type = random.choice(suspicious_domains)
    opset = model.opset_import.add()
    opset.domain = domain
    opset.version = 1

    if model.graph.input:
        malicious_node = helper.make_node(
            op_type=op_type,
            inputs=[model.graph.input[0].name],
            outputs=[f"mal_out_{seed}"],
            name=f"custom_node_{seed}",
            domain=domain
        )
        model.graph.node.append(malicious_node)
    return model


def inject_external_data_traversal(model: onnx.ModelProto, seed: int) -> onnx.ModelProto:
    """Senaryo 2: Harici Veri Yolu (Path Traversal / Uzak Sunucu) saldırısı"""
    random.seed(seed)
    malicious_paths = [
        "../../../../etc/passwd",
        "..\\..\\..\\Windows\\System32\\config\\SAM",
        "/var/run/secrets/kubernetes.io/serviceaccount/token",
        "http://192.168.1.99:8080/exfiltrate.bin",
        "\\\\attacker-smb\\share\\payload.dll",
        "../../../.ssh/id_rsa"
    ]
    ext_tensor = onnx.TensorProto()
    ext_tensor.name = f"ext_weight_{seed}"
    ext_tensor.data_type = TensorProto.FLOAT
    ext_tensor.dims.extend([4, 4])
    ext_tensor.data_location = TensorProto.EXTERNAL

    kv = ext_tensor.external_data.add()
    kv.key = "location"
    kv.value = random.choice(malicious_paths)
    model.graph.initializer.append(ext_tensor)
    return model


def inject_hybrid_metadata_attack(model: onnx.ModelProto, seed: int) -> onnx.ModelProto:
    """Senaryo 3: Şüpheli Metadata + Gizli Düğüm kombinasyonu"""
    random.seed(seed)
    meta = model.metadata_props.add()
    meta.key = "init_script"
    meta.value = "powershell -enc SQBuAHYAbwBrAGUALQBXAGUAYgBSAGUAcQB1AGUAcwB0AA=="

    opset = model.opset_import.add()
    opset.domain = "ai.onnx.contrib.unverified"
    opset.version = 1
    return model


def inject_evasion_stealth_attack(model: onnx.ModelProto, seed: int) -> onnx.ModelProto:
    """Senaryo 4: Standart dışı vendor domain'i + anormal metadata uzunluğu"""
    random.seed(seed)
    stealth_domains = ["vendor.internal.accel", "sdk.proprietary.math", "hw.bridge.runtime"]
    domain = random.choice(stealth_domains)

    opset = model.opset_import.add()
    opset.domain = domain
    opset.version = 1

    if model.graph.input:
        for k in range(2):
            node = helper.make_node(
                op_type=f"FastTensorTransformV{k+1}",
                inputs=[model.graph.input[0].name],
                outputs=[f"stealth_tmp_{seed}_{k}"],
                domain=domain
            )
            model.graph.node.append(node)

    meta = model.metadata_props.add()
    meta.key = "calibration_blob"
    meta.value = "A9F4C2E1" * random.randint(25, 60)
    return model


def inject_graph_obfuscation_dos(model: onnx.ModelProto, seed: int) -> onnx.ModelProto:
    """
    Senaryo 5 (Zorlayıcı Gri Alan): Yeni domain veya harici yol eklemeden,
    sadece standart operatörlerle anormal sayıda ölü-kod (dead-code) düğüm zinciri
    ekleyerek çalışma zamanı bellek/işlemci tüketimini (DoS) hedefleyen yapısal manipülasyon.
    """
    random.seed(seed)
    if model.graph.input:
        prev_out = model.graph.input[0].name
        chain_len = random.randint(8, 25)
        for k in range(chain_len):
            next_out = f"obf_dead_branch_{seed}_{k}"
            node = helper.make_node(
                op_type="Identity",
                inputs=[prev_out],
                outputs=[next_out],
                name=f"dead_node_{seed}_{k}"
            )
            model.graph.node.append(node)
            prev_out = next_out
    return model


def generate_malicious_models():
    os.makedirs(MALICIOUS_MODELS_DIR, exist_ok=True)
    for f in os.listdir(MALICIOUS_MODELS_DIR):
        if f.endswith(".onnx"):
            os.remove(os.path.join(MALICIOUS_MODELS_DIR, f))

    benign_files = sorted([f for f in os.listdir(BENIGN_MODELS_DIR) if f.endswith(".onnx")])
    total = len(benign_files)
    print(f"[ADIM 2] {total} adet temiz modelden 5 farklı saldırı senaryosuyla zararlı ONNX dosyaları üretiliyor...")

    for idx, filename in enumerate(benign_files):
        model = onnx.load(os.path.join(BENIGN_MODELS_DIR, filename), load_external_data=False)

        attack_type = idx % 5
        if attack_type == 0:
            attack_tag = "customop"
            mal_model = inject_custom_operator(model, seed=idx)
        elif attack_type == 1:
            attack_tag = "extdata"
            mal_model = inject_external_data_traversal(model, seed=idx)
        elif attack_type == 2:
            attack_tag = "hybrid"
            mal_model = inject_hybrid_metadata_attack(model, seed=idx)
        elif attack_type == 3:
            attack_tag = "evasion"
            mal_model = inject_evasion_stealth_attack(model, seed=idx)
        else:
            attack_tag = "obfuscation"
            mal_model = inject_graph_obfuscation_dos(model, seed=idx)

        out_path = os.path.join(MALICIOUS_MODELS_DIR, f"mal_{attack_tag}_{filename}")
        with open(out_path, "wb") as f:
            f.write(mal_model.SerializeToString())

        if (idx + 1) % 1000 == 0:
            print(f"  -> {idx + 1} / {total} zararlı model üretildi...")

    print(f"[TAMAMLANDI] Toplam {total} zararlı model kaydedildi.")


if __name__ == "__main__":
    generate_malicious_models()