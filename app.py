import os
import tempfile
import joblib
import onnx
import pandas as pd
import streamlit as st
from src.static_scanner import inspect_onnx_file

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_BUNDLE_PATH = os.path.join(BASE_DIR, "models_saved", "onnx_detector_bundle.pkl")

st.set_page_config(
    page_title="ONNX Tedarik Zinciri Güvenlik Tarayıcısı",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ ONNX Model & Tedarik Zinciri Statik Güvenlik Tarayıcısı")
st.caption("Kural Tabanlı İmza Analizi + Makine Öğrenmesi (LightGBM) Hibrit Tespit Motoru — Güvenli Statik Okuma (load_external_data=False)")
st.divider()


@st.cache_resource
def load_detector_bundle():
    if not os.path.exists(MODEL_BUNDLE_PATH):
        return None
    return joblib.load(MODEL_BUNDLE_PATH)


bundle = load_detector_bundle()

if bundle is None:
    st.error("Eğitilmiş model paketi bulunamadı! Lütfen önce `python src/ml_classifier.py` komutunu çalıştırın.")
    st.stop()

clf = bundle["model"]
feature_cols = bundle["feature_columns"]
threshold = bundle["threshold"]

# Sol Panel: Bilgi & Mimari Özeti
with st.sidebar:
    st.header("⚙️ Sistem Mimarisi")
    st.info(
        "**1. Katman (Statik Protobuf Parser):**\n"
        "Model ağırlıkları çalıştırılmadan graf, opset, `external_data` ve metadata şeması okunur.\n\n"
        "**2. Katman (Kural Tabanlı Motor):**\n"
        "Path Traversal (`..`), uzak URL (`http/smb`) ve tehlikeli operatör imzaları kontrol edilir.\n\n"
        "**3. Katman (LightGBM Sınıflandırıcı):**\n"
        "CIC-IoT2023 tabanlı 10.000 ONNX modeliyle eğitilmiş yapısal anomali tespiti uygulanır."
    )
    st.metric("Eğitim Veri Seti", "10.000 ONNX")
    st.metric("Hibrit Test F1-Score", "%99.65")

# Dosya Yükleme Alanı
uploaded_file = st.file_uploader(
    "Analiz edilecek .onnx model dosyasını seçin veya sürükleyip bırakın:",
    type=["onnx"]
)

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".onnx") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name

    try:
        # 1. Statik Analiz ve Öznitelik Çıkarımı
        scan_result = inspect_onnx_file(tmp_path)
        scan_result["file_name"] = uploaded_file.name

        # 2. ML Tahmini
        X_input = pd.DataFrame([scan_result])[feature_cols]
        ml_prob = float(clf.predict_proba(X_input)[0][1])
        rule_triggered = int(scan_result["rule_triggered"])

        # 3. Hibrit Karar (Kural tetiklendiyse veya ML olasılığı eşiği geçerse ZARARLI)
        is_malicious = (rule_triggered == 1) or (ml_prob >= threshold)
        final_risk_score = 100.0 if rule_triggered == 1 else round(ml_prob * 100, 2)

        # Sonuç Kartları
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            if is_malicious:
                st.error("🚨 DURUM: ZARARLI (MALICIOUS)")
            else:
                st.success("✅ DURUM: TEMİZ (BENIGN)")
        with col2:
            st.metric("Hibrit Risk Skoru", f"%{final_risk_score:.2f}")
        with col3:
            st.metric("ML Anomali Olasılığı", f"%{ml_prob * 100:.2f}")
        with col4:
            st.metric("Kural İhlali Sayısı", scan_result["rule_alert_count"])

        st.divider()

        # Açıklanabilirlik (XAI) & Bulgu Detayları
        left_col, right_col = st.columns([1.2, 1])

        with left_col:
            st.subheader("🔍 Güvenlik Bulguları & Açıklanabilirlik (XAI)")
            if rule_triggered == 1:
                st.warning("**Kural Tabanlı Tespit Motoru Alarmı Tetiklendi:**")
                for alert in scan_result["rule_details"].split(" | "):
                    st.markdown(f"- ❌ `{alert}`")
            elif is_malicious:
                st.warning(
                    "**Kural imzası bulunmadı ancak ML modeli yapısal anomali tespit etti:**\n"
                    f"- Toplam Graf Düğümü: `{scan_result['total_nodes']}`\n"
                    f"- Standart Dışı Domain Sayısı: `{scan_result['non_standard_domain_count']}`\n"
                    f"- Maksimum Metadata Uzunluğu: `{scan_result['max_meta_len']}` karakter"
                )
            else:
                st.success("Dosyada zararlı özel operatör, path traversal veya yapısal graf anomalisi saptanmadı.")

            # ONNX İç Yapı Önizlemesi (Opset, External Data, Metadata)
            model_proto = onnx.load(tmp_path, load_external_data=False)
            st.subheader("📦 Opset Domain & Harici Veri Özeti")
            opsets = [{"Domain": op.domain or "ai.onnx (varsayılan)", "Versiyon": op.version} for op in model_proto.opset_import]
            st.dataframe(pd.DataFrame(opsets), use_container_width=True, hide_index=True)

            ext_list = []
            for t in model_proto.graph.initializer:
                if t.data_location == onnx.TensorProto.EXTERNAL:
                    loc = next((kv.value for kv in t.external_data if kv.key == "location"), "Bilinmiyor")
                    ext_list.append({"Tensor Adı": t.name, "Harici Veri Yolu (location)": loc})
            if ext_list:
                st.markdown("**Harici Veri (External Data) Referansları:**")
                st.dataframe(pd.DataFrame(ext_list), use_container_width=True, hide_index=True)

        with right_col:
            st.subheader("📊 Çıkarılan Yapısal ONNX Öznitelikleri")
            feat_df = pd.DataFrame({
                "Öznitelik": feature_cols,
                "Değer": [scan_result[c] for c in feature_cols]
            })
            st.dataframe(feat_df, use_container_width=True, hide_index=True, height=540)

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)