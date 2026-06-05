import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Verileri yükleyelim (Orijinal ve İşlenmiş)
# Not: Orijinal dosyada fiyatlar metin olduğu için basit bir temizlik yapıyoruz ki çizilebilsin
df_raw = pd.read_csv('steam-games.csv')
df_processed = pd.read_csv('processed_steam_data.csv')

# Orijinal fiyatı çizilebilir hale getirmek için geçici temizlik
df_raw['original_price_clean'] = pd.to_numeric(
    df_raw['original_price'].astype(str).replace({r'[^0-9.]': ''}, regex=True), 
    errors='coerce'
).fillna(0)

# 2. Grafik Alanını Oluşturalım (2 satır, 2 sütun)
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Hafta 4: Aykırı Değer (Outlier) Analizi Öncesi ve Sonrası', fontsize=18)

# --- FİYAT ANALİZİ ---
# Önce (Original Price)
sns.boxplot(x=df_raw['original_price_clean'], ax=axes[0, 0], color='salmon')
axes[0, 0].set_title('Fiyat Dağılımı: İşlem Öncesi (Ham Veri)')
axes[0, 0].set_xlabel('Fiyat')

# Sonra (Processed Price)
sns.boxplot(x=df_processed['original_price'], ax=axes[0, 1], color='lightgreen')
axes[0, 1].set_title('Fiyat Dağılımı: IQR Capping Sonrası (Rafine)')
axes[0, 1].set_xlabel('Fiyat (Sınırlandırılmış)')

# --- YORUM SAYISI ANALİZİ ---
# Önce (Review Count)
sns.boxplot(x=df_raw['overall_review_count'], ax=axes[1, 0], color='salmon')
axes[1, 0].set_title('Yorum Sayısı: İşlem Öncesi')
axes[1, 0].set_xlabel('Yorum Sayısı')

# Sonra (Review Count)
sns.boxplot(x=df_processed['overall_review_count'], ax=axes[1, 1], color='lightgreen')
axes[1, 1].set_title('Yorum Sayısı: IQR Capping Sonrası')
axes[1, 1].set_xlabel('Yorum Sayısı (Sınırlandırılmış)')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()