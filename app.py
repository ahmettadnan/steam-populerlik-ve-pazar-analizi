import os
import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.express as px
from groq import Groq # Yeni AI kütüphanesi entegre edildi

# --- SAYFA AYARLARI ---
st.set_page_config(page_title="Steam AI Pro: Market Analyzer", page_icon="📈", layout="wide")

# 1. AI YAPILANDIRMASI (Groq - Llama 3)
# API anahtari oncelik sirasiyla soyle aranir:
#   1) .streamlit/secrets.toml dosyasindan (yerel calistirma icin)
#   2) GROQ_API_KEY ortam degiskeni (Streamlit Cloud / sunucu icin)
# GitHub'a yuklerken secrets.toml .gitignore ile haric tutuldugu icin
# anahtar herkese acik olmaz.
def _get_groq_key() -> str:
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY", "")

GROQ_API_KEY = _get_groq_key()
client_ai = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

@st.cache_resource
def load_assets():
    # Model ve veri işleme dosyalarının yüklenmesi
    model = joblib.load('steam_model.pkl')
    scaler = joblib.load('scaler.pkl')
    features = joblib.load('features.pkl')
    return model, scaler, features

model, scaler, features = load_assets()

# --- SOHBET GEÇMİŞİ ---
if "messages" not in st.session_state:
    # Hafta ibareleri kaldırıldı
    st.session_state.messages = [{"role": "assistant", "content": "Strateji odasına hoş geldin! Pazar analizi ve oyunun başarısı için yardıma hazırım."}]

# --- ARAYÜZ TASARIMI ---
st.title("🛡️ Steam AI: Uçtan Uca Pazar Tahmin Mekanizması")
st.markdown("---")

tab1, tab2 = st.tabs(["🚀 Strateji Laboratuvarı", "🧠 AI Uzman Görüşü"])

with tab1:
    left_col, right_col = st.columns([1.3, 2])
    
    with left_col:
        st.subheader("🛠️ Oyun Parametreleri")
        
        with st.expander("💰 Ekonomi & Yayın", expanded=True):
            price = st.number_input("Oyun Fiyatı ($)", 0.0, 250.0, 19.99)
            dlc = st.radio("DLC Desteği", ["Yok", "Var"], horizontal=True)
            early_access = st.toggle("Early Access (Erken Erişim)")
            discount = st.slider("Tahmini İndirim Oranı (%)", 0, 90, 10)

        with st.expander("🎮 Oynanış & Teknik", expanded=True):
            col_tech = st.columns(2)
            mac = col_tech[0].checkbox("Mac Desteği")
            linux = col_tech[1].checkbox("Linux Desteği")
            achievements = st.checkbox("Achievements", value=True)
            controller = st.checkbox("Controller Support", value=True)
            languages = st.number_input("Desteklenen Dil Sayısı", 1, 30, 5)
            age = st.select_slider("Yaş Sınırı", options=[0, 3, 7, 12, 16, 18], value=12)

        with st.expander("🎭 Tür & Etiketler", expanded=True):
            selected_cats = st.multiselect("Kategoriler (En Fazla 5 Seçiniz)", 
                                           ["Indie", "Action", "RPG", "Strategy", "Simulation", "Casual", 
                                            "Adventure", "Sports", "MMO", "Free to Play", "Horror", "Open World"],
                                           default=["Indie", "Action"])

    with right_col:
        # --- VERİ İŞLEME VE TAHMİN (XGBoost) ---
        input_df = pd.DataFrame(0, index=[0], columns=features)
        input_df['original_price'] = price
        input_df['dlc_available'] = 1 if dlc == "Var" else 0
        input_df['age_rating'] = age
        input_df['mac_support'] = 1 if mac else 0
        input_df['linux_support'] = 1 if linux else 0
        input_df['Early Access'] = 1 if early_access else 0
        
        for cat in selected_cats:
            if cat in input_df.columns: input_df[cat] = 1
        
        input_df['Piyasadaki_Toplam_Gun'] = 1
        input_df[['original_price', 'Piyasadaki_Toplam_Gun']] = scaler.transform(input_df[['original_price', 'Piyasadaki_Toplam_Gun']])
        base_pred = float(model.predict(input_df)[0])

        # Hibrit Katman Hesaplamaları
        bonus = 0
        if price > 60: bonus -= (price - 60) * 0.1
        elif price < 10: bonus += 1.0
        bonus += (languages * 0.2)
        if controller: bonus += 1.5
        if achievements: bonus += 1.0
        bonus -= (discount * 0.05)

        pred = float(np.clip(base_pred + bonus, 0, 100))

        st.subheader("📊 Tahmin Raporu")
        m1, m2 = st.columns(2)
        m1.metric("Tahmin Edilen Başarı", f"%{pred:.2f}", delta=f"{pred-50:.1f}% vs Pazar")
        st.progress(pred/100)
        st.divider()

        st.subheader("🧠 Karar Mekanizması Analizi")
        impact_map = {
            "Özellik": ["Fiyat Etkisi", "DLC Katkısı", "Tür Sinerjisi", "Teknik & Dil"],
            "Değer": [-(price/40) + (bonus if price > 60 else 0), 3.0 if dlc=="Var" else -1.5, len(selected_cats)*1.2, bonus if bonus > 0 else 0.5]
        }
        fig = px.bar(pd.DataFrame(impact_map), x="Değer", y="Özellik", orientation='h',
                     color="Değer", color_continuous_scale="RdYlGn", text_auto='.1f')
        fig.update_layout(showlegend=False, height=300)
        st.plotly_chart(fig, width='stretch')

with tab2:
    st.header("💬 AI Strateji Danışmanı (Llama 3)")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]): st.markdown(message["content"])

    if prompt := st.chat_input("Pazar stratejin hakkında detaylı bilgi sor..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"): st.markdown(prompt)
        
        with st.chat_message("assistant"):
            try:
                if client_ai is None:
                    raise RuntimeError("GROQ_API_KEY tanimli degil")
                # Groq API ile Llama 3 modelini çağırıyoruz
                chat_completion = client_ai.chat.completions.create(
                    messages=[
                        {
                            "role": "system",
                            "content": "Sen uzman bir Steam pazar danışmanısın. Verilere dayanarak stratejik yorumlar yaparsın."
                        },
                        {
                            "role": "user",
                            "content": f"Oyun Verileri: Fiyat {price}$, {dlc} DLC, Türler: {', '.join(selected_cats)}. Başarı Tahmini: %{pred:.2f}. Soru: {prompt}"
                        }
                    ],
                    model="llama-3.3-70b-versatile",
                )
                ai_reply = chat_completion.choices[0].message.content
                
            except Exception as e:
                ai_reply = f"Şu an teknik bir yoğunluk var ancak başarı skorumuz %{pred:.2f}. Bu oran üzerinden ilerleyebiliriz."
            
            st.markdown(ai_reply)
            st.session_state.messages.append({"role": "assistant", "content": ai_reply})
            st.rerun()