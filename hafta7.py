import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings

# Gereksiz uyarıları gizle
warnings.filterwarnings('ignore')

print("--- Hafta 7: Özellik Mühendisliği (Feature Engineering) Başladı ---\n")

# 1. İşlenmiş veriyi yükle
df = pd.read_csv('processed_steam_data.csv')
print(f"Başlangıç Veri Boyutu: {df.shape}")

# ==============================================================================
# GÖREV 1: Zaman Bazlı Özellik Türetimi (Temporal Features)
# ==============================================================================
print("Adım 1: Zaman Bazlı Özellikler (Temporal Features) Türetiliyor...")
if 'Yıl' in df.columns:
    df['Oyun_Yasi'] = 2026 - df['Yıl']
    
if 'Ay' in df.columns:
    df['Yayinlanma_Donemi'] = df['Ay'].apply(lambda x: (x%12 + 3)//3)

# ==============================================================================
# GÖREV 2: Yapımcı Prestij ve Yayıncı Gücü Skorlaması
# ==============================================================================
print("Adım 2: Yapımcı ve Yayıncı Gücü Skorlaması Yapılıyor...")
if 'developer' in df.columns and 'Success_Ratio' in df.columns:
    dev_prestige = df.groupby('developer')['Success_Ratio'].mean().to_dict()
    df['Dev_Prestige_Score'] = df['developer'].map(dev_prestige).fillna(0)

if 'publisher' in df.columns and 'Success_Ratio' in df.columns:
    pub_prestige = df.groupby('publisher')['Success_Ratio'].mean().to_dict()
    df['Pub_Prestige_Score'] = df['publisher'].map(pub_prestige).fillna(0)

# ==============================================================================
# GÖREV 3: Kategorik Veri Kodlama (One-Hot & Label Encoding)
# ==============================================================================
print("Adım 3: Kategorik Veriler Seyreltik Matrislere Çevriliyor (One-Hot Encoding)...")
if 'genres' in df.columns:
    genres_dummies = df['genres'].str.get_dummies(sep=',')
    genres_dummies.columns = [col.strip() for col in genres_dummies.columns]
    
    top_genres = genres_dummies.sum().nlargest(15).index
    genres_dummies = genres_dummies[top_genres]
    
    df = pd.concat([df, genres_dummies], axis=1)

# Yinelenen (kopya) sütun isimlerini temizliyoruz (Indie, Action gibi çiftlemeleri önler)
df = df.loc[:, ~df.columns.duplicated()]

# ==============================================================================
# GÖREV 4: Özellik Ölçeklendirme ve Standardizasyon (StandardScaler)
# ==============================================================================
print("Adım 4: Ortak Varyans ve Ölçek Düzlemi İçin Standardizasyon Uygulanıyor...")
scaler = StandardScaler()

cols_to_scale = ['original_price', 'overall_review_count', 'Oyun_Yasi', 'Dev_Prestige_Score', 'Pub_Prestige_Score']
cols_to_scale = [c for c in cols_to_scale if c in df.columns]

if cols_to_scale:
    df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])

# ==============================================================================
# GÖREV 5: Boyut İndirgeme ve Multikolinerite Denetimi (GÜNCELLENDİ)
# ==============================================================================
print("Adım 5: Multikolinerite (Yüksek Korelasyon) Denetimi Yapılıyor...")
numeric_features = df.select_dtypes(include=[np.number])
corr_matrix = numeric_features.corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

# HEDEF DEĞİŞKENİ KORUMA ALTINA ALIYORUZ!
target_col = 'Success_Ratio'

# Target haricindeki yüksek korelasyonlu sütunları bul
to_drop = [column for column in upper.columns if any(upper[column] > 0.85) and column != target_col]

if to_drop:
    print(f"  -> Model karmaşıklığını azaltmak için silinen özellikler: {to_drop}")
    df.drop(columns=to_drop, inplace=True)
else:
    print("  -> Kritik derecede Multikolinerite saptanmadı, boyut korundu.")

# ==============================================================================
# GÖREV 6: Makine Öğrenmesine Hazır Son Veri Setini (ML-Ready) Kaydetme
# ==============================================================================
# 1. Elle tespit ettiğimiz gereksiz metin ve redundant (tekrar eden) sütunları siliyoruz
drop_text_cols = [
    'app_id', 'title', 'developer', 'publisher', 'genres', 'categories',
    'release_date', 'discount_percentage', 'discounted_price', 'age_rating', 
    'content_descriptor', 'about_the_game', 'short_description'
]
drop_text_cols = [c for c in drop_text_cols if c in df.columns]
df.drop(columns=drop_text_cols, inplace=True, errors='ignore')

# 2. SON GÜVENLİK KİLİDİ: Gözden kaçan herhangi bir metin (string/object) sütunu varsa
# makine hata vermesin diye sadece ve sadece "sayısal" (numeric) sütunları tutuyoruz.
df = df.select_dtypes(include=[np.number])

# Kayıt İşlemi
output_filename = 'ml_ready_steam_data.csv'
df.to_csv(output_filename, index=False)

print(f"\n--- Hafta 7 Tamamlandı! ---")
print(f"Final ML Veri Boyutu (Satır, Özellik): {df.shape}")