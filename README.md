# ONNX Modelleri İçin Hibrit Statik Güvenlik Tarayıcısı

Yapay zeka tedarik zinciri güvenliği kapsamında `.onnx` model dosyalarını **hiçbir şekilde çalıştırmadan (`load_external_data=False`)** Protobuf şeması üzerinden inceleyen **Kural Tabanlı + Makine Öğrenmesi (LightGBM)** hibrit statik güvenlik analiz aracıdır.

## Özellikler
- **Güvenli Statik Analiz:** Harici ağırlık referanslarını yüklemeden graf topolojisi, `opset_import` domain listesi, `external_data` yolları ve metadata alanlarını ayrıştırır.
- **Hibrit Tespit Mimarisi:** Bilinen imzaları (`ExecutePayload`, Path Traversal `..`, uzak URL, gizli komutlar) kural tabanıyla yakalarken; imza gizleyen (evasion) ve graf şişirme (obfuscation) saldırılarını 15 yapısal öznitelik üzerinden eğitilmiş **LightGBM** modeliyle tespit eder.
- **Etkileşimli Arayüz (Streamlit):** Sürükle-bırak `.onnx` taraması ve Açıklanabilir Yapay Zeka (XAI) bulgu paneli sunar.

## Performans Karşılaştırması (10.000 ONNX Test Seti)
| Yöntem | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Sadece Kural Tabanlı Tarama | %76.15 | %100.00 | %52.30 | %68.68 |
| **Hibrit Sistem (Kural + LightGBM)** | **%99.65** | **%100.00** | **%99.30** | **%99.65** |

## Kurulum ve Çalıştırma
```bash
pip install -r requirements.txt
streamlit run app.py