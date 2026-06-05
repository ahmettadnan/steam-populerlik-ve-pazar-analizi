import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
import warnings

# Gereksiz uyarıları gizle
warnings.filterwarnings('ignore')

print("--- Hafta 12: Açıklanabilir Yapay Zeka (XAI) ve Karar Şeffaflığı Başladı ---\n")

# 1. VERİ YÜKLEME VE HAZIRLIK
df = pd.read_csv('hafta9_advanced_ml_ready.csv')

# KRİTİK GÜNCELLEME: Modelin "ID" ezberlemesini ve sızıntıları engelliyoruz
# app_id ve review_count, modelin genelleme yeteneğini bozan yanlılık kaynaklarıdır.
drop_cols = ['Success_Ratio', 'app_id', 'overall_review_count']
X = df.drop(columns=[c for c in drop_cols if c in df.columns])
y = df['Success_Ratio']

# Hafta 11'in şampiyonu XGBoost'u hızlıca eğitiyoruz
model = xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42)
model.fit(X, y)

# ==============================================================================
# GÖREV 1 & 3: SHAP ENTEGRASYONU VE RAPORLAMA
# ==============================================================================
print("Adım 1: SHAP değerleri hesaplanıyor...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

print("Adım 2: SHAP Summary Plot oluşturuluyor...")
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X, show=False)
plt.title("Hafta 12: SHAP Global Özellik Önem Sıralaması (Temizlenmiş)", fontsize=14)
plt.show()

# ==============================================================================
# GÖREV 2: LIME İLE YEREL YORUMLANABİLİRLİK
# ==============================================================================
print("\nAdım 3: LIME Explainer kuruluyor...")
lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=X.values, # DataFrame yerine doğrudan değerleri veriyoruz
    feature_names=X.columns.tolist(),
    mode='regression'
)

# Rastgele bir oyun seçip nedenini açıklayalım
sample_idx = 10
print(f"Adım 4: {sample_idx} indisli oyun için yerel açıklama üretiliyor...")

# HATA ÇÖZÜMÜ: .values ekleyerek veriyi saf dizi formatına çevirdik
exp = lime_explainer.explain_instance(
    X.iloc[sample_idx].values, 
    model.predict, 
    num_features=5
)

print("\n[ LIME Yerel Karar Analizi ]")
for feature, weight in exp.as_list():
    direction = "POZİTİF (+)" if weight > 0 else "NEGATİF (-)"
    print(f"-> {feature}: {direction} Etki (Ağırlık: {weight:.4f})")

# ==============================================================================
# GÖREV 4: MODELİN YANLILIK (BIAS) DENETİMİ
# ==============================================================================
print("\nAdım 5: Yanlılık denetimi ve Güvenilirlik tescili yapılıyor...")
plt.figure(figsize=(10, 6))
shap.plots.bar(explainer(X), show=False)
plt.title("Hafta 12: Ortalama Mutlak SHAP Değerleri (Final Bias Kontrolü)")
plt.show()

print("\n--- Hafta 12: XAI Süreci Başarıyla Tamamlandı! ---")