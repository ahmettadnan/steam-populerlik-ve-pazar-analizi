import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Görsel stil ayarları
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)

# 1. Veriyi Yükleme
df = pd.read_csv('processed_steam_data.csv')

# --- GÖREV 1: Oyun Türü ve Kategori Dominansı Analizi ---
# Türler genelde virgülle ayrılmış stringlerdir, bunları ayrıştırıp analiz ediyoruz
if 'genres' in df.columns:
    # Türleri ayırıp her türü ayrı bir satır yapıyoruz
    genres_df = df.assign(genres=df['genres'].str.split(',')).explode('genres')
    genres_df['genres'] = genres_df['genres'].str.strip()
    
    # En çok oyun üretilen ilk 15 tür
    top_genres = genres_df['genres'].value_counts().head(15)
    
    # Arz-Talep Dengesi (Üretim vs Başarı Oranı)
    genre_success = genres_df.groupby('genres')['Success_Ratio'].mean().loc[top_genres.index]
    
    fig, ax1 = plt.subplots(figsize=(14, 7))
    ax2 = ax1.twinx()
    
    sns.barplot(x=top_genres.index, y=top_genres.values, ax=ax1, palette="viridis", alpha=0.7)
    sns.lineplot(x=top_genres.index, y=genre_success.values, ax=ax2, color='red', marker='o', linewidth=2)
    
    ax1.set_title('Oyun Türü Dominansı: Üretim Hacmi vs. Başarı Oranı', fontsize=16)
    ax1.set_ylabel('Toplam Oyun Sayısı (Arz)', color='blue')
    ax2.set_ylabel('Ortalama Başarı Oranı (Talep/Kalite)', color='red')
    plt.xticks(rotation=45)
    plt.show()

# --- GÖREV 2: Fiyat Dağılımı ve İdeal Fiyat (Sweet Spot) Tespiti ---
if 'original_price' in df.columns:
    plt.figure(figsize=(12, 6))
    
    # Fiyat segmentleri histogramı
    sns.histplot(df[df['original_price'] < 100]['original_price'], bins=30, kde=True, color='teal')
    
    # Başarı oranıyla ilişkisini göstermek için fiyatları binleyelim
    df['price_bin'] = pd.cut(df['original_price'], bins=[0, 10, 20, 30, 50, 100, 500])
    price_impact = df.groupby('price_bin')['Success_Ratio'].mean()
    
    plt.title('Fiyat Dağılımı ve Pazar Doygunluk Noktaları', fontsize=16)
    plt.xlabel('Fiyat Segmentleri')
    plt.ylabel('Oyun Sayısı')
    plt.show()

# --- GÖREV 3: Yıllık Trendler ve Tarihsel Pazar Büyüme İvmesi ---
if 'Yıl' in df.columns:
    yearly_data = df.groupby('Yıl').agg({'app_id': 'count', 'Success_Ratio': 'mean'}).reset_index()
    # Sadece anlamlı bir tarih aralığına odaklanalım (örneğin 2000 sonrası)
    yearly_data = yearly_data[yearly_data['Yıl'] >= 2000]
    
    plt.figure(figsize=(14, 6))
    sns.lineplot(data=yearly_data, x='Yıl', y='app_id', marker='s', label='Eklenen Oyun Sayısı', linewidth=2.5)
    plt.title('Yıllık Pazar Büyüme İvmesi ve Doygunluk Periyotları', fontsize=16)
    plt.ylabel('Yeni Kayıt Sayısı')
    plt.show()

# --- GÖREV 4: Platform Uyumluluk ve Çarpan Etkisi ---
platforms = ['win_support', 'mac_support', 'linux_support']
platform_counts = [df[p].sum() for p in platforms]

# Platformların Pazar Payı (Daire Grafiği)
plt.figure(figsize=(8, 8))
plt.pie(platform_counts, labels=['Windows', 'Mac', 'Linux'], autopct='%1.1f%%', colors=['skyblue', 'silver', 'orange'], startangle=140)
plt.title('İşletim Sistemleri Arasındaki Pazar Dağılımı', fontsize=16)
plt.show()

# Çoklu Platform Desteğinin Başarıya Çarpan Etkisi
df['platform_count'] = df[platforms].sum(axis=1)
platform_multiplier = df.groupby('platform_count')['Success_Ratio'].mean()

plt.figure(figsize=(10, 6))
sns.barplot(x=platform_multiplier.index, y=platform_multiplier.values, palette="magma")
plt.title('Çoklu Platform Desteğinin Başarı Oranı Üzerindeki Çarpan Etkisi', fontsize=16)
plt.xlabel('Desteklenen Platform Sayısı')
plt.ylabel('Ortalama Başarı Oranı')
plt.show()

print("\nHafta 5: EDA ve Görselleştirme Analizleri Tamamlandı.")