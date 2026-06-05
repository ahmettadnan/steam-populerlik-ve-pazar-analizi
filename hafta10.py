import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, cross_validate
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb
import warnings

# Gereksiz uyarıları gizle
warnings.filterwarnings('ignore')

print("--- Hafta 10: Model Yarıştırma (Benchmarking) ve Optimum Algoritma Seçimi ---\n")

# Veri Yükleme (Hafta 9'un kusursuz çıktısı)
df = pd.read_csv('hafta9_advanced_ml_ready.csv')

# GİZLİ KOPYA KAĞIDINI İMHA ET (Data Leakage Önlemi)
if 'overall_review_count' in df.columns:
    df.drop('overall_review_count', axis=1, inplace=True)

X = df.drop('Success_Ratio', axis=1)
y = df['Success_Ratio']

# ==============================================================================
# GÖREV 1: Adil Test Arenası ve Çapraz Doğrulama (K-Fold, k=10)
# ==============================================================================
print("Adım 1: 10-Fold (k=10) Çapraz Doğrulama test arenası kuruluyor...")
kf = KFold(n_splits=10, shuffle=True, random_state=42)

# Aday Modellerin Tanımlanması
models = {
    'Multiple Linear Regression (Baseline)': LinearRegression(),
    'Random Forest': RandomForestRegressor(random_state=42, n_estimators=100, max_depth=10),
    'XGBoost': xgb.XGBRegressor(random_state=42, max_depth=5),
    'LightGBM': lgb.LGBMRegressor(random_state=42, max_depth=5, verbose=-1)
}

# ==============================================================================
# GÖREV 3 & 4: Metrik Seçimi ve Aşırı Öğrenme (Overfitting) Denetimi
# ==============================================================================
scoring = {
    'r2': 'r2',
    'mae': 'neg_mean_absolute_error',
    'rmse': 'neg_root_mean_squared_error'
}

results = []

print("Adım 2: Modeller arenada kapıştırılıyor (Bu işlem donanıma bağlı olarak birkaç dakika sürebilir)...\n")

for name, model in models.items():
    # return_train_score=True -> Eğitim ve Test uçurumunu hesaplamak için zorunlu!
    cv_results = cross_validate(model, X, y, cv=kf, scoring=scoring, return_train_score=True, n_jobs=-1)

    # Çıktıları pozitif değerlere çevirip ortalamalarını alıyoruz
    train_rmse = -cv_results['train_rmse'].mean()
    test_rmse = -cv_results['test_rmse'].mean()
    test_mae = -cv_results['test_mae'].mean()
    test_r2 = cv_results['test_r2'].mean()

    # Aşırı Öğrenme (Overfitting) Uçurumu: Eğitim RMSE ile Test RMSE arasındaki % fark
    overfit_gap_percent = ((test_rmse - train_rmse) / train_rmse) * 100

    results.append({
        'Model': name,
        'Test RMSE': test_rmse, # Şampiyonluk Kriteri
        'Train RMSE': train_rmse,
        'Overfit Gap (%)': overfit_gap_percent,
        'Test MAE': test_mae,
        'Test R2': test_r2
    })

# Sonuçları DataFrame'e çevir ve şampiyonluk metriklerine (Test RMSE) göre sırala
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by='Test RMSE', ascending=True).reset_index(drop=True)

# ==============================================================================
# ÇIKTILARI EKRANA BASTIRMA VE ŞAMPİYONUN İLANI
# ==============================================================================
print("="*70)
print(" 🏆 MODEL PERFORMANS TABLOSU (Test RMSE Skoruna Göre Sıralı)")
print("="*70)

for index, row in results_df.iterrows():
    print(f"[{row['Model']}]")
    print(f"  Test RMSE : {row['Test RMSE']:.4f} (Hedef Metrik)")
    print(f"  Train RMSE: {row['Train RMSE']:.4f}")
    print(f"  Overfitting Farkı (Varyans): %{row['Overfit Gap (%)']:.2f}")
    print(f"  Test MAE  : {row['Test MAE']:.4f}")
    print(f"  Test R2   : {row['Test R2']:.4f}\n")

# ==============================================================================
# GÖREV 2: Baseline (Taban Çizgisi) Kıyaslaması ve Maliyet/Performans
# ==============================================================================
baseline_rmse = results_df[results_df['Model'] == 'Multiple Linear Regression (Baseline)']['Test RMSE'].values[0]
champion = results_df.iloc[0]

improvement = ((baseline_rmse - champion['Test RMSE']) / baseline_rmse) * 100

print("="*70)
print(" 👑 KARAR VE ŞAMPİYONUN İLANI")
print("="*70)
print(f"1. Taban Çizgisi (Baseline): Multiple Linear Regression (RMSE: {baseline_rmse:.4f})")
print(f"2. ŞAMPİYON MODEL: {champion['Model']}")
print(f"3. Karmaşıklık Kıyası (Kazanım): Ağaç tabanlı şampiyon model, basit baseline modele göre tahmindeki hatayı %{improvement:.2f} oranında azalttı.")

# 4. Madde: Stabilite ve Aşırı Öğrenme Kararı
if champion['Overfit Gap (%)'] > 20:
    print(f"4. Stabilite Onayı: DİKKAT! Model hatayı azalttı ancak Eğitim ve Test arasında %{champion['Overfit Gap (%)']:.2f} uçurum var. Aşırı öğrenme sınırında!")
else:
    print(f"4. Stabilite Onayı: Başarılı. Şampiyon model, eğitim ve test arasında sadece %{champion['Overfit Gap (%)']:.2f} sapma ile veriyi ezberlemeden genellemeyi başarmıştır.")

print("\n--- Hafta 10 Benchmarking Süreci Tamamlandı! ---")

import matplotlib.pyplot as plt
import seaborn as sns

# ==============================================================================
# GÖREV 5: ŞAMPİYONLAR LİGİ GÖRSELLEŞTİRMESİ (RAPORLAMA İÇİN)
# ==============================================================================
print("\nAdım 3: Model karşılaştırma grafikleri oluşturuluyor...")

# Grafikler için yan yana iki pencere açıyoruz
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 1. Grafik: Hata Payı (Test RMSE) - Düşük olan kazanır
# En düşük RMSE'ye sahip olanı (Şampiyonu) vurgulamak için renk paletini ayarladık
sns.barplot(x='Model', y='Test RMSE', data=results_df, ax=axes[0], palette='viridis')
axes[0].set_title('Model Başarısı: Test RMSE Skoru\n(Hata Payı - Daha Düşük Daha İyi)', fontsize=14, fontweight='bold')
axes[0].set_ylabel('RMSE Skoru')
axes[0].tick_params(axis='x', rotation=15) # İsimler birbirine girmesin diye hafif eğdik

# Sütunların tepesine skorları yazdıralım
for i, v in enumerate(results_df['Test RMSE']):
    axes[0].text(i, v + 0.5, f"{v:.2f}", ha='center', fontweight='bold', fontsize=11)

# 2. Grafik: Stabilite ve Aşırı Öğrenme (Overfitting) Uçurumu
sns.barplot(x='Model', y='Overfit Gap (%)', data=results_df, ax=axes[1], palette='magma')
axes[1].set_title('Stabilite: Aşırı Öğrenme (Overfitting) Riski\n(Eğitim ve Test Arasındaki Uçurum - Daha Düşük Daha İyi)', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Varyans Farkı (%)')
axes[1].tick_params(axis='x', rotation=15)

# Sütunların tepesine yüzdeleri yazdıralım
for i, v in enumerate(results_df['Overfit Gap (%)']):
    axes[1].text(i, v + 0.2, f"%{v:.2f}", ha='center', fontweight='bold', fontsize=11)

plt.tight_layout()
plt.show()