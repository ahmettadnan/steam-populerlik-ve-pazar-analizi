import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, KFold
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
import matplotlib.pyplot as plt
import seaborn as sns

# Gereksiz uyarıları gizle
warnings.filterwarnings('ignore')

print("--- Hafta 8: Gerçekçi Tahmin Modeli (Anti-Data Leakage) Başladı ---\n")

# 1. Veriyi Yükleme
df = pd.read_csv('ml_ready_steam_data.csv')
df = df.fillna(0)
df.columns = df.columns.str.replace(r'[\[\]<>]', '_', regex=True)

# ==============================================================================
# GÖREV 1: VERİ SIZINTISINI (DATA LEAKAGE) ENGELLEME
# Oyun çıkmadan önce bilemeyeceğimiz "geleceğe dair" tüm bilgileri siliyoruz.
# ==============================================================================
print("Adım 1: Makinenin 'kopya çekmesini' engellemek için yorum ve ödül verileri siliniyor...")
leakage_cols = [
    'overall_review_count', 'overall_review_%', 
    'recent_review_count', 'recent_review_%', 'awards'
]
# Sadece veri setinde olanları düşür (Hata vermemesi için)
leakage_cols = [c for c in leakage_cols if c in df.columns]
df.drop(columns=leakage_cols, inplace=True, errors='ignore')

# Hedef değişkenimiz ve özelliklerimiz
X = df.drop('Success_Ratio', axis=1)
y = df['Success_Ratio']

print(f"Eğitime Giren Özellik Sayısı (Kopyalar Temizlendikten Sonra): {X.shape[1]}")

# ==============================================================================
# GÖREV 2: Veri Bölümleme ve Çapraz Doğrulama
# ==============================================================================
print("\nAdım 2: Veri Seti %80 Eğitim ve %20 Test Olarak Bölünüyor...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
cv_strategy = KFold(n_splits=5, shuffle=True, random_state=42)

def evaluate_model(name, model, X_test, y_test):
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    
    print(f"\n[ {name} Gerçekçi Performans Sonuçları ]")
    print(f"R-Squared (R2) Skoru : {r2:.4f} (Modelin açıklayıcılık gücü)")
    print(f"Ortalama Mutlak Hata (MAE) : {mae:.4f}")
    print(f"Kök Ortalama Kare Hata (RMSE) : {rmse:.4f}")
    return r2, mae, rmse

# ==============================================================================
# GÖREV 3: Model Seçimi ve Hiperparametre Eğitimi
# ==============================================================================

# --- MODEL 1: LINEAR REGRESSION ---
print("\nAdım 3: Linear Regression (Baseline) Modeli Eğitiliyor...")
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_r2, lr_mae, lr_rmse = evaluate_model("Linear Regression", lr_model, X_test, y_test)

# --- MODEL 2: RANDOM FOREST REGRESSOR ---
print("\nAdım 4: Random Forest Regressor Eğitiliyor (Bu işlem 1-2 dakika sürebilir)...")
rf_param_grid = {
    'n_estimators': [100, 150],
    'max_depth': [10, 20]
}
rf_grid = GridSearchCV(RandomForestRegressor(random_state=42), rf_param_grid, cv=3, scoring='r2', n_jobs=-1)
rf_grid.fit(X_train, y_train)

print(f"Bulunan En İyi Parametreler: {rf_grid.best_params_}")
best_rf_model = rf_grid.best_estimator_
rf_r2, rf_mae, rf_rmse = evaluate_model("Random Forest Regressor", best_rf_model, X_test, y_test)

# --- MODEL 3: XGBOOST REGRESSOR ---
print("\nAdım 5: XGBoost Regressor Eğitiliyor...")
xgb_param_grid = {
    'n_estimators': [100, 200],
    'learning_rate': [0.05, 0.1],
    'max_depth': [5, 7]
}
xgb_grid = GridSearchCV(xgb.XGBRegressor(random_state=42, objective='reg:squarederror'), xgb_param_grid, cv=3, scoring='r2', n_jobs=-1)
xgb_grid.fit(X_train, y_train)

print(f"Bulunan En İyi Parametreler: {xgb_grid.best_params_}")
best_xgb_model = xgb_grid.best_estimator_
xgb_r2, xgb_mae, xgb_rmse = evaluate_model("XGBoost Regressor", best_xgb_model, X_test, y_test)

print("\n--- Gerçekçi Modelleme Süreci Tamamlandı! ---")

# ==============================================================================
# GÖREV 4: MODEL PERFORMANSLARININ GÖRSELLEŞTİRİLMESİ (RAPORLAMA İÇİN)
# ==============================================================================
print("\nAdım 6: Performans grafikleri oluşturuluyor...")

# Verileri grafik için hazırlayalım
models = ['Linear Regression', 'Random Forest', 'XGBoost']
r2_scores = [lr_r2, rf_r2, xgb_r2]
mae_scores = [lr_mae, rf_mae, xgb_mae]

# Yan yana iki grafik alanı oluşturalım
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 1. Grafik: R2 Skoru (Açıklayıcılık Gücü - Daha Yüksek Daha İyi)
sns.barplot(x=models, y=r2_scores, ax=axes[0], palette='viridis')
axes[0].set_title('Model Karşılaştırması: R2 Skoru\n(Pazarı Ne Kadar Anlıyoruz?)', fontsize=14)
axes[0].set_ylabel('R2 Skoru (0 ile 1 arası)')
axes[0].set_ylim(0, max(r2_scores) * 1.2) # Barlar çok tepeye yapışmasın diye boşluk bırakıyoruz
for i, v in enumerate(r2_scores):
    axes[0].text(i, v + 0.005, f"{v:.4f}", ha='center', fontweight='bold', fontsize=11)

# 2. Grafik: MAE (Ortalama Hata - Daha Düşük Daha İyi)
sns.barplot(x=models, y=mae_scores, ax=axes[1], palette='magma')
axes[1].set_title('Model Karşılaştırması: Ortalama Mutlak Hata (MAE)\n(Tahminlerde Ne Kadar Sapıyoruz?)', fontsize=14)
axes[1].set_ylabel('Hata Puanı')
for i, v in enumerate(mae_scores):
    axes[1].text(i, v + 0.5, f"{v:.2f}", ha='center', fontweight='bold', fontsize=11)

plt.tight_layout()
plt.show()