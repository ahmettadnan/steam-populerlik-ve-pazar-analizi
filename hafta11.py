import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import warnings

# Gereksiz uyarıları gizle
warnings.filterwarnings('ignore')

print("--- Hafta 11: İleri Seviye Algoritmik Modelleme (XGBoost & Random Forest) Başladı ---\n")

# 1. VERİ YÜKLEME VE KOPYA İMHASI (Data Leakage Önlemi)
df = pd.read_csv('hafta9_advanced_ml_ready.csv')

# Sızıntı yapan kopya sütununu temizliyoruz
if 'overall_review_count' in df.columns:
    df.drop('overall_review_count', axis=1, inplace=True)

X = df.drop('Success_Ratio', axis=1)
y = df['Success_Ratio']

# ==============================================================================
# GÖREV 4: İZOLE VALİDASYON HATTI KURULUMU
# Final testi ve Erken Durdurma kontrolü için veriyi 3'e bölüyoruz.
# ==============================================================================
print("Adım 1: Veri; Eğitim, Doğrulama (Validation) ve Test setlerine ayrılıyor...")
X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Erken Durdurma mekanizması için izole doğrulama seti
X_train, X_val, y_train, y_val = train_test_split(X_train_full, y_train_full, test_size=0.15, random_state=42)

# ==============================================================================
# GÖREV 1 & 3: RANDOM FOREST (BAGGING) VE PARAMETRE TANIMLAMASI
# İstikrar sağlamak ve düşük varyans üretmek için mimari entegre ediliyor.
# ==============================================================================
print("\nAdım 2: Random Forest (Bagging) mimarisi entegre ediliyor...")
rf_model = RandomForestRegressor(
    n_estimators=200,      # Toplam ağaç sayısı
    max_depth=15,         # Maksimum derinlik
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train_full, y_train_full) 

# ==============================================================================
# GÖREV 2, 3 & 4: XGBOOST (BOOSTING) VE EARLY STOPPING MEKANİZMASI
# ==============================================================================
print("Adım 3: XGBoost (Boosting) adaptasyonu ve Erken Durdurma başlatılıyor...")

# HATA ÇÖZÜMÜ: 'early_stopping_rounds' buraya (constructor içine) taşındı.
xgb_model = xgb.XGBRegressor(
    n_estimators=1000,     
    max_depth=6,          
    learning_rate=0.05,    
    random_state=42,
    objective='reg:squarederror',
    early_stopping_rounds=10 # Ezberlemeyi önleyen kontrol mekanizması
)

xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)], # Model her adımda kendini bu izole sette test eder
    verbose=False
)

print(f"-> XGBoost Eğitimi Durduruldu. En iyi iterasyon (ağaç sayısı): {xgb_model.best_iteration}")

# ==============================================================================
# PERFORMANS ANALİZİ VE KARŞILAŞTIRMA
# ==============================================================================
def get_metrics(model, X_t, y_t):
    preds = model.predict(X_t)
    rmse = np.sqrt(mean_squared_error(y_t, preds))
    r2 = r2_score(y_t, preds)
    return rmse, r2

rf_rmse, rf_r2 = get_metrics(rf_model, X_test, y_test)
xgb_rmse, xgb_r2 = get_metrics(xgb_model, X_test, y_test)

print("\n" + "="*45)
print(" 🌲 RANDOM FOREST (Bagging) Sonuçları")
print(f" RMSE: {rf_rmse:.4f} | R2: {rf_r2:.4f}")
print("-"*45)
print(" 🚀 XGBOOST (Boosting) Sonuçları")
print(f" RMSE: {xgb_rmse:.4f} | R2: {xgb_r2:.4f}")
print("="*45)

# GÖRSELLEŞTİRME: Mimari Kıyaslaması
models = ['Random Forest', 'XGBoost']
rmses = [rf_rmse, xgb_rmse]

plt.figure(figsize=(8, 5))
plt.bar(models, rmses, color=['#008080', '#FF8C00'])
plt.title('Hafta 11: Algoritmik Mimari Kıyaslaması (RMSE)')
plt.ylabel('Hata Payı (RMSE - Düşük Olan Daha İyi)')
for i, v in enumerate(rmses):
    plt.text(i, v + 0.1, f"{v:.2f}", ha='center', fontweight='bold')
plt.show()

print("\n--- Hafta 11 Modelleme Stratejisi Başarıyla Tamamlandı! ---")