import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
import joblib

print("--- Final Modeli Hazırlanıyor (XGBoost) ---")

# 1. Veriyi Yükle ve Temizle
df = pd.read_csv('hafta9_advanced_ml_ready.csv')

# ÖNEMLİ: Hafta 12'de tespit ettiğimiz yanlılıkları ve kopyaları siliyoruz
drop_cols = ['Success_Ratio', 'app_id', 'overall_review_count']
X = df.drop(columns=[c for c in drop_cols if c in df.columns])
y = df['Success_Ratio']

# 2. Ölçekleyiciyi (Scaler) Hazırla ve Uygula
scaler = StandardScaler()
X[['original_price', 'Piyasadaki_Toplam_Gun']] = scaler.fit_transform(X[['original_price', 'Piyasadaki_Toplam_Gun']])

# 3. Şampiyon Modeli Eğit (Hafta 11'deki en iyi parametrelerle)
# En iyi iterasyonun 224 olduğunu görmüştük
model = xgb.XGBRegressor(
    n_estimators=224, 
    max_depth=6, 
    learning_rate=0.05, 
    random_state=42,
    objective='reg:squarederror'
)
model.fit(X, y)

# 4. Arayüz için gerekli her şeyi kaydet
joblib.dump(model, 'steam_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(X.columns.tolist(), 'features.pkl')

print("\n✅ Şampiyon paketlendi! Klasöründe 'steam_model.pkl' oluştu.")