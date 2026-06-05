import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings

# Gereksiz uyarıları gizle
warnings.filterwarnings('ignore')

print("--- Hafta 9: Gelişmiş Özellik Mühendisliği ve Veri Dönüşümü Başladı ---\n")

# Temizlenmiş ana veriyi yüklüyoruz (Baştan, en saf haliyle alıyoruz)
df = pd.read_csv('processed_steam_data.csv')
print(f"Başlangıç Veri Boyutu: {df.shape}")

# ==============================================================================
# 3. ZAMANSAL ÖZNİTELİKLERİN TÜRETİLMESİ (Temporal Feature Derivation)
# ==============================================================================
print("Adım 1: Yayım tarihi parçalanıyor ve kümülatif 'Piyasada Geçen Gün' hesaplanıyor...")
if 'release_date' in df.columns:
    # Tarih formatına çevir
    df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
    
    # Yıl, Ay ve Haftanın Günü (Pazar dinamikleri için)
    df['Yayin_Yili'] = df['release_date'].dt.year
    df['Yayin_Ayi'] = df['release_date'].dt.month
    df['Haftanin_Gunu'] = df['release_date'].dt.dayofweek # 0: Pazartesi, 6: Pazar
    
    # Oyunun piyasada geçirdiği toplam gün sayısı (Güncel tarih referans alınarak)
    bugun = pd.to_datetime('today')
    df['Piyasadaki_Toplam_Gun'] = (bugun - df['release_date']).dt.days

# ==============================================================================
# 4. YÜKSEK KARDİNALİTE (High Cardinality) YÖNETİMİ VE GÜRÜLTÜ AZALTMA
# ==============================================================================
print("Adım 2: 'Boyut Laneti'ni önlemek için %1'in altındaki yayıncılar 'Diğer' olarak gruplanıyor...")
for col in ['developer', 'publisher']:
    if col in df.columns:
        # Pazar payı (frekans) hesaplama
        freq = df[col].value_counts(normalize=True)
        # %1'in (0.01) altındaki nadir etiketleri tespit et
        rare_labels = freq[freq < 0.01].index
        # Nadir olanları 'Other' (Diğer) kategorisi altında topla
        df[col] = df[col].apply(lambda x: 'Other' if x in rare_labels else x)

# ==============================================================================
# 1. KATEGORİK VERİ KODLAMA (Encoding) VE MATRİS TASARIMI
# ==============================================================================
print("Adım 3: One-Hot Encoding uygulanıyor (Kukla Değişken Tuzağı'ndan kaçınılarak)...")

# Klasik kategorik sütunlar (Yayıncı ve Geliştirici - artık 'Other' ile sıkıştırılmış halde)
cat_cols = ['developer', 'publisher']
cat_cols_present = [c for c in cat_cols if c in df.columns]

if cat_cols_present:
    # drop_first=True komutu 'Dummy Variable Trap' (Kukla Değişken Tuzağı) engeller
    df = pd.get_dummies(df, columns=cat_cols_present, drop_first=True)

# Türler (Genres) için virgülle ayrılmış veriyi One-Hot yapma
if 'genres' in df.columns:
    genres_dummies = df['genres'].str.get_dummies(sep=',')
    genres_dummies.columns = [col.strip() for col in genres_dummies.columns]
    
    # Dummy Variable Trap engellemek için ilk sütunu (alfabetik ilk türü) manuel düşürüyoruz
    genres_dummies = genres_dummies.iloc[:, 1:] 
    
    df = pd.concat([df, genres_dummies], axis=1)

# Yinelenen (kopya) sütun isimlerini temizle
df = df.loc[:, ~df.columns.duplicated()]

# ==============================================================================
# 2. ÖZNİTELİK ÖLÇEKLENDİRME (Feature Scaling) PROTOKOLÜ
# ==============================================================================
print("Adım 4: Ortak varyans düzlemi için StandardScaler entegrasyonu yapılıyor...")
scaler = StandardScaler()

# Ölçeklendirilecek sürekli sayısal veriler (Fiyat, İnceleme Sayısı, Geçen Gün)
# HEDEF DEĞİŞKEN (Success_Ratio) ASLA ÖLÇEKLENDİRİLMEZ!
cols_to_scale = ['original_price', 'overall_review_count', 'Piyasadaki_Toplam_Gun']
cols_to_scale = [c for c in cols_to_scale if c in df.columns]

if cols_to_scale:
    df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])

# ==============================================================================
# SON TEMİZLİK VE VERİ SIZINTISI (Data Leakage) GÜVENLİĞİ
# ==============================================================================
# Modelin kopya çekmesini sağlayan "gelecekten gelen" yorum metriklerini siliyoruz
leakage_cols = ['overall_review_%', 'recent_review_count', 'recent_review_%', 'awards']
df.drop(columns=[c for c in leakage_cols if c in df.columns], inplace=True, errors='ignore')

# Makinenin okuyamayacağı tüm metin sütunlarını siliyoruz
df = df.select_dtypes(include=[np.number])

# NaN verileri doldur
df = df.fillna(0)

# Kayıt İşlemi
output_filename = 'hafta9_advanced_ml_ready.csv'
df.to_csv(output_filename, index=False)

print(f"\n--- Hafta 9 Tamamlandı! ---")
print(f"Gelişmiş tekniklerle dönüştürülen veri seti '{output_filename}' olarak kaydedildi.")
print(f"Final Veri Boyutu (Satır, Özellik): {df.shape}")