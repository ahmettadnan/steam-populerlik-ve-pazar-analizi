# Hafta 1: Teknik Altyapı Yapılandırması ve Veri Entegrasyonu

# Analitik Geliştirme Ortamı ve Paket Yönetimi
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Global ayar: Sayısal değerlerin okunabilir formatta gösterimi
pd.set_option('display.float_format', '{:.2f}'.format)

# Büyük Veri Setinin Bellek Optimizasyonu ile Yüklenmesi (Ingestion)
file_path = 'steam-games.csv'
df = pd.read_csv(file_path, low_memory=False)

# Bellek Kullanımı Düzeltmesi
memory_usage_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)
print(f"-> Bellek Kullanımı: {memory_usage_mb:.2f} MB")

# Eksiksiz Veri Anatomisi Tablosu
print("\nEksiksiz Veri Anatomisi Tablosu:")
data_overview = pd.DataFrame({
    'Sütun Adı': df.columns,
    'Veri Tipi (Dtype)': df.dtypes,
    'Eksik Değer (NaN)': df.isnull().sum(),
    'Doluluk Oranı (%)': (100 * (1 - df.isnull().mean())).round(2).astype(str) + '%'
})
print(data_overview)

# Yapısal Veri Denetimi ve Öznitelik Anatomisi İncelemesi
print("\nVeri Setinin İlk 5 Satırı:")
print(df.head())

# overall_review_count ve original_price sütunları için sayısal hassasiyet analizi
print("\nOverall Review Count Sütunu Analizi:")
print(df['overall_review_count'].describe().rename(index={
    'count': 'Kayıt Sayısı',
    'mean': 'Ortalama',
    'std': 'Standart Sapma',
    'min': 'Minimum',
    '25%': '1. Çeyrek',
    '50%': 'Medyan',
    '75%': '3. Çeyrek',
    'max': 'Maksimum'
}))

print("\nOriginal Price Sütunu Analizi:")
if 'original_price' in df.columns:
    print(df['original_price'].describe().rename(index={
        'count': 'Kayıt Sayısı',
        'unique': 'Benzersiz',
        'top': 'En Çok Tekrar Eden',
        'freq': 'Frekans'
    }))
else:
    print("'original_price' sütunu bulunamadı.")

# Veri Kaynağı Güvenilirliği ve Eşsizlik Kontrolü
print("\nMükerrer Kayıt Kontrolü:")
duplicate_count = df.duplicated(subset=['app_id']).sum()
print(f"Mükerrer kayıt sayısı: {duplicate_count}")

# Hafta 2: Veri Tanıma ve İstatistiksel Profilleme Analizi

# Betimsel ve İleri İstatistiksel Profilleme Analizleri
# 'original_price' sütununu float veri tipine dönüştürmek için ön işlem
if 'original_price' in df.columns:
    df['original_price'] = pd.to_numeric(df['original_price'].astype(str).replace({r'₹': '', r',': ''}, regex=True), errors='coerce')


print("\nBetimsel ve İleri İstatistiksel Profilleme Analizleri:")
if 'overall_review_count' in df.columns:
    print("Overall Review Count Sütunu İstatistikleri:")
    print(df['overall_review_count'].describe().rename(index={
        'count': 'Kayıt Sayısı',
        'mean': 'Ortalama',
        'std': 'Standart Sapma',
        'min': 'Minimum',
        '25%': '1. Çeyrek',
        '50%': 'Medyan',
        '75%': '3. Çeyrek',
        'max': 'Maksimum'
    }))
    print(f"Çarpıklık (Skewness): {df['overall_review_count'].skew():.2f}")

if 'original_price' in df.columns:
    print("\nOriginal Price Sütunu İstatistikleri:")
    print(df['original_price'].describe().rename(index={
        'count': 'Kayıt Sayısı',
        'mean': 'Ortalama',
        'std': 'Standart Sapma',
        'min': 'Minimum',
        '25%': '1. Çeyrek',
        '50%': 'Medyan',
        '75%': '3. Çeyrek',
        'max': 'Maksimum'
    }))
    print(f"Çarpıklık (Skewness): {df['original_price'].skew():.2f}")

# Kategorik ve Sürekli Değişken Sınıflandırması
print("\nKategorik ve Sürekli Değişken Sınıflandırması:")
categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
numerical_columns = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
print("Kategorik Değişkenler:", categorical_columns)
print("Sürekli Değişkenler:", numerical_columns)

# Eksik Veri (Missing Value) ve Boş Kayıt Tespiti
print("\nEksik Veri ve Boş Kayıt Tespiti:")
missing_values = df.isnull().sum()
print("Eksik Değer Sayıları:")
print(missing_values[missing_values > 0])

# 'Free to Play' içeriği analizi
if 'original_price' in df.columns:
    free_to_play_missing = df[(df['original_price'].isnull()) & (df['discounted_price'] == 'Free')]
    print(f"Free to Play olup fiyat bilgisi eksik olan kayıt sayısı: {len(free_to_play_missing)}")

# Hafta 3: Veri Temizleme ve Analitik Ön İşleme
print("\nHafta 3: Veri Temizleme ve Analitik Ön İşleme")

# 1. Fiyat Normalizasyonu
if 'original_price' in df.columns:
    # 'Free to Play' -> 0.0, temizlik ve float dönüşümü
    df['original_price'] = df['original_price'].astype(str).replace({
        r'₹': '', 
        r'\$': '', 
        r',': '', 
        'Free to Play': '0.0'
    }, regex=True)
    df['original_price'] = pd.to_numeric(df['original_price'], errors='coerce').fillna(0.0)
    print("Fiyat normalizasyonu tamamlandı.")

# 2. Veri Filtrasyonu
# Negatif fiyatların temizlenmesi
rows_before = len(df)
df = df[~(df['original_price'] < 0)]
print(f"Negatif fiyatlı {rows_before - len(df)} satır silindi.")

# Gelecek tarihli kayıtların temizlenmesi (Sınır: 1 Mayıs 2026)
rows_before = len(df)
df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
cutoff_date = pd.Timestamp('2026-05-01')
df = df[df['release_date'] <= cutoff_date]
print(f"Gelecek tarihli {rows_before - len(df)} satır silindi.")

# Mükerrer kayıtların temizlenmesi
rows_before = len(df)
df = df.drop_duplicates()
print(f"Mükerrer {rows_before - len(df)} satır silindi.")

# 3. DateTime Standardizasyonu
if 'release_date' in df.columns:
    df['Yıl'] = df['release_date'].dt.year
    df['Ay'] = df['release_date'].dt.month
    df['Çeyrek'] = df['release_date'].dt.quarter
    print("Tarih sütunundan 3 yeni sütun (Yıl, Ay, Çeyrek) eklendi.")

# 4. Metin Temizliği
if 'title' in df.columns:
    df['title'] = df['title'].astype(str).str.replace(r'[^a-zA-Z0-9\s]', '', regex=True).str.strip()
    print("Oyun başlıkları standart formata getirildi.")

# 5. Boolean (0-1) Dönüşümü
for col in ['win_support', 'mac_support', 'linux_support']:
    if col in df.columns:
        df[col] = df[col].astype(int)
print("Platform destek sütunları binary formatına çevirildi.")

# --- HAFTA 4: AYKIRI DEĞER ANALİZİ VE VERİ BÜTÜNLÜĞÜ ---
print("\nHafta 4: Aykırı Değer Analizi ve Veri Bütünlüğü Başladı")

# 1. Hassas Outlier Tespiti ve Capping (Baskılama) - GÜNCELLENDİ
# Fiyat sütunundaki sıfırlanma sorununu önlemek için %95'lik dilim (Percentile) kullanıyoruz
if 'original_price' in df.columns:
    upper_limit_price = df['original_price'].quantile(0.95)
    df['original_price'] = df['original_price'].clip(upper=upper_limit_price)
    print(f"original_price sütunu için %95 dilimi ({upper_limit_price}) ile baskılama uygulandı.")

# overall_review_count için standart IQR yöntemine devam ediyoruz
if 'overall_review_count' in df.columns:
    Q1 = df['overall_review_count'].quantile(0.25)
    Q3 = df['overall_review_count'].quantile(0.75)
    IQR = Q3 - Q1
    upper_limit_rev = Q3 + 1.5 * IQR
    df['overall_review_count'] = df['overall_review_count'].clip(upper=upper_limit_rev)
    print("overall_review_count sütunu için IQR baskılama (capping) uygulandı.")

# 2. Türetilmiş Başarı Metriği: Success Ratio Formülasyonu
# Pozitif ve toplam yorumları kullanarak normalize edilmiş bir başarı oranı oluşturuyoruz
if 'overall_review_count' in df.columns:
    max_reviews = df['overall_review_count'].max()
    min_reviews = df['overall_review_count'].min()
    
    # Success Ratio normalizasyonu (0-100 arası)
    # Sıfıra bölme hatasını engellemek için kontrol eklenmiştir
    if max_reviews != min_reviews:
        df['Success_Ratio'] = ((df['overall_review_count'] - min_reviews) / (max_reviews - min_reviews)) * 100
    else:
        df['Success_Ratio'] = 0
    print("'Success_Ratio' metriği başarıyla türetildi ve normalize edildi.")

# 3. Veri Tutarlılığı ve Kayıt Bütünlüğü Denetimi
# app_id bazlı eşsizlik kontrolü ve mantıksal denetim
if 'app_id' in df.columns:
    is_unique = df['app_id'].is_unique
    if is_unique:
        print("Veri Bütünlüğü Onaylandı: Tüm app_id kayıtları eşsizdir.")
    else:
        # Eğer hala varsa mükerrerleri son bir kez temizle
        df = df.drop_duplicates(subset=['app_id'])
        print("Veri Tutarlılığı: app_id bazlı mükerrer kayıtlar temizlendi.")

# 4. İşlenmiş Veri Setinin (Dataset) Finalizasyonu ve Kaydı
# Tüm işlemler bittikten sonra veriyi EDA fazı için kaydediyoruz
output_file = 'processed_steam_data.csv'
df.to_csv(output_file, index=False)

print(f"\n--- HAFTA 4 TAMAMLANDI ---")
print(f"Final Veri Seti: {output_file}")
print(f"Toplam Satır Sayısı: {len(df)}")
print(f"Toplam Sütun Sayısı: {len(df.columns)}")