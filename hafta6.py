import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols

# 1. Veriyi Yükleme
df = pd.read_csv('processed_steam_data.csv')

# --- GÖREV 1: Gelişmiş Korelasyon Isı Haritaları (Heatmaps) ---
# Sadece sayısal sütunları seçiyoruz
numeric_cols = df.select_dtypes(include=[np.number]).columns
corr_matrix = df[numeric_cols].corr()

plt.figure(figsize=(14, 10))
# annot_kws ile sayıların boyutunu küçülterek kutulara sığmasını sağladık
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', linewidths=0.5, annot_kws={"size": 8})
plt.title('Değişkenler Arası Korelasyon Isı Haritası (Korelasyon Matrisi)', fontsize=16)
# Eksen yazılarını döndürerek taşmayı engelledik
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# --- GÖREV 2: Çok Değişkenli Saçılım ve Kümeleme Analizi ---
# Fiyat segmenti ve başarı puanının etkileşim üzerindeki birleşik etkisi
plt.figure(figsize=(14, 8))
scatter = sns.scatterplot(data=df, x='original_price', y='Success_Ratio', 
                        size='overall_review_count', hue='overall_review_count',
                        sizes=(20, 500), alpha=0.6, palette='viridis')

plt.title('Fiyat vs Başarı vs Etkileşim: Pazarın Karlı Alanları', fontsize=16)
plt.xlabel('Fiyat (Capped at 479)')
plt.ylabel('Başarı Oranı (Success Ratio)')
# Lejant kutusunu dışarıya taşmayacak şekilde konumlandırdık
plt.legend(title='Etkileşim (Yorum Sayısı)', bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0.)
plt.tight_layout()
plt.show()

# --- GÖREV 3: Varyans Analizi (ANOVA) ve Hipotez Doğrulama ---
# Hipotez: Farklı oyun türleri arasında başarı oranları (Success_Ratio) istatistiksel olarak farklı mıdır?

# Türleri ayrıştırıp en popüler 5 türü seçelim (İstatistiksel güç için)
if 'genres' in df.columns:
    genres_exploded = df.assign(genres=df['genres'].str.split(',')).explode('genres')
    genres_exploded['genres'] = genres_exploded['genres'].str.strip()
    top_5_genres = genres_exploded['genres'].value_counts().nlargest(5).index
    # .reset_index(drop=True) ekleyerek duplicate index hatasını çözdük
    anova_data = genres_exploded[genres_exploded['genres'].isin(top_5_genres)].reset_index(drop=True)

    # ANOVA Testi (Success_Ratio ~ genres)
    model = ols('Success_Ratio ~ genres', data=anova_data).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)
    
    print("\n--- ANOVA Testi Sonuçları ---")
    print(anova_table)
    
    # .iloc[0] kullanarak KeyError hatasını giderdik
    p_value = anova_table['PR(>F)'].iloc[0]
    print(f"\nP-Value: {p_value:.10f}")
    
    if p_value < 0.05:
        print("Sonuç: İstatistiksel olarak ANLAMLI. Türler arasında başarı farkı tesadüf değil!")
    else:
        print("Sonuç: Anlamlı bir fark saptanmadı.")

    # ANOVA Görselleştirmesi (Box Plot)
    plt.figure(figsize=(12, 6))
    # hue ve legend ekleyerek Future Warning uyarısını giderdik
    sns.boxplot(x='genres', y='Success_Ratio', data=anova_data, palette='Pastel1', hue='genres', legend=False)
    plt.title('En Popüler 5 Tür Arasındaki Başarı Oranı Dağılımı (ANOVA)', fontsize=16)
    plt.tight_layout()
    plt.show()