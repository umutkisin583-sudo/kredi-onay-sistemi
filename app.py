import streamlit as st
import pandas as pd
import time
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# ==========================================
# 1. SAYFA TASARIMI VE YAPILANDIRMA (Geniş Ekran)
# ==========================================
st.set_page_config(page_title="MBP Risk Engine | Kredi Analiz", page_icon="🏛️", layout="wide")


# ==========================================
# 2. YAPAY ZEKA MOTORU (Arka Planda Önbellekli Çalışır)
# ==========================================
@st.cache_resource
def modelleri_egit():
    df = pd.read_csv('train.csv')

    # Eksikleri Doldurma
    df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].mean())
    df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode()[0])
    for col in ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Credit_History']:
        df[col] = df[col].fillna(df[col].mode()[0])

    df_ml = df.drop(columns=["Loan_ID"])

    # Label Encoding
    le = LabelEncoder()
    kategorik_kolonlar = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area',
                          'Loan_Status']
    for col in kategorik_kolonlar:
        df_ml[col] = le.fit_transform(df_ml[col].astype(str))

    X = df_ml.drop(columns=["Loan_Status"])
    y = df_ml["Loan_Status"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Özellik Ölçekleme (StandardScaler) - Matematiksel adalet için
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Standart Model (Lojistik Regresyon)
    log_model = LogisticRegression(max_iter=1000)
    log_model.fit(X_train_scaled, y_train)

    # Katı/Gelişmiş Model (Random Forest)
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train_scaled, y_train)

    return log_model, rf_model, scaler, X.columns


log_model, rf_model, scaler, kolonlar = modelleri_egit()

# ==========================================
# 3. SOL MENÜ (SIDEBAR) - PROFESYONEL AYARLAR
# ==========================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2830/2830284.png", width=60)  # Şık bir banka ikonu
    st.title("MBP Risk Engine")
    st.markdown("Güvenli kredi değerlendirme altyapısı.")
    st.divider()

    st.markdown("### ⚙️ Sistem Ayarları")
    # Random Forest önerilen olarak güncellendi
    risk_tipi = st.radio("Karar Algoritması:",
                         ["Derinlemesine Yapay Zeka (Önerilen)",
                          "Standart İstatistiksel Tarama"])

    st.divider()
    st.info(
        "💡 **Bilgi:** Derinlemesine model, rastgele orman (Random Forest) mimarisini kullanarak müşterinin tüm finansal geçmişini çapraz analiz eder.")

# ==========================================
# 4. ANA EKRAN (KULLANICI ARAYÜZÜ)
# ==========================================
st.markdown("## 🏛️ Yeni Müşteri Kredi Başvurusu")
st.markdown("Lütfen başvuru formunu eksiksiz doldurunuz. Sistem, anlık olarak risk puanlaması yapacaktır.")
st.markdown("<br>", unsafe_allow_html=True)

# Verileri daha profesyonel durması için 3 farklı bloğa böldük
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("#### 👤 Demografik Bilgiler")
    gnd_secim = st.selectbox("Cinsiyet", ["Kadın", "Erkek"])
    mrd_secim = st.selectbox("Medeni Durum", ["Bekar", "Evli"])
    dep_secim = st.selectbox("Bakmakla Yükümlü Kişi", ["0", "1", "2", "3+"])

with col2:
    st.markdown("#### 🎓 Meslek & Eğitim")
    edu_secim = st.selectbox("Eğitim Durumu", ["Mezun", "Mezun Değil"])
    emp_secim = st.selectbox("Kendi İşinin Sahibi mi?", ["Hayır", "Evet"])
    prp_secim = st.selectbox("Yaşanan Bölge", ["Kırsal", "Yarı Kentsel", "Şehir"])

with col3:
    st.markdown("#### 💰 Finansal Talepler")
    ainc = st.number_input("Aylık Net Gelir ($)", min_value=0, value=4500, step=500)
    cinc = st.number_input("Kefil/Eş Geliri ($)", min_value=0, value=0, step=500)
    lamt = st.number_input("İstenen Kredi (Bin $)", min_value=0, value=120, step=10)
    trm = st.selectbox("Vade Süresi (Ay)", [12, 36, 60, 120, 180, 240, 300, 360, 480], index=7)

st.divider()

# En kritik veri olan Sicil bilgisini en alta dikkat çekici şekilde alıyoruz
st.markdown("#### 💳 Kredi Risk Sicili Merkezi (KRM)")
crh_secim = st.radio("Müşterinin geçmiş bankacılık verileri nasıldır?",
                     ["Kötü (Daha önce takibe düşmüş veya ödemeleri aksatmış)",
                      "İyi (Ödemelerini düzenli yapan, risksiz sicil)"],
                     horizontal=True)

st.markdown("<br>", unsafe_allow_html=True)

# ==========================================
# 5. HESAPLAMA VE SONUÇ EKRANI
# ==========================================
# Değerleri sayılara çevirme
gnd = 1 if gnd_secim == "Erkek" else 0
mrd = 1 if mrd_secim == "Evli" else 0
dep = 3 if dep_secim == "3+" else int(dep_secim)
edu = 0 if edu_secim == "Mezun" else 1
emp = 1 if emp_secim == "Evet" else 0
crh = 1.0 if "İyi" in crh_secim else 0.0
prp = 0 if prp_secim == "Kırsal" else (1 if prp_secim == "Yarı Kentsel" else 2)

# Buton tasarımı
if st.button("🚀 RISK ANALİZİNİ BAŞLAT", use_container_width=True, type="primary"):

    # Gerçekçi bir "İşlem Yapılıyor" efekti eklendi
    with st.spinner("Merkezi veritabanına bağlanılıyor ve algoritmalar çalıştırılıyor..."):
        time.sleep(1.5)  # Sistemi 1.5 saniye bekletir, gerçekçi hava katar

        # Veriyi paketle ve StandardScaler ile ölçekle
        yeni_musteri_verisi = pd.DataFrame([[gnd, mrd, dep, edu, emp, ainc, cinc, lamt, trm, crh, prp]],
                                           columns=kolonlar)
        yeni_musteri_scaled = scaler.transform(yeni_musteri_verisi)

        # Seçime göre tahmin yap
        if "Standart" in risk_tipi:
            tahmin_sonucu = log_model.predict(yeni_musteri_scaled)[0]
            model_ismi = "Lojistik Regresyon (Standart Profil)"
        else:
            tahmin_sonucu = rf_model.predict(yeni_musteri_scaled)[0]
            model_ismi = "Random Forest (Derinlemesine Yapay Zeka)"

    # Sonuçların Gösterimi (Modern Card Tasarımı)
    st.markdown("<br>", unsafe_allow_html=True)
    if tahmin_sonucu == 1:
        st.success("### ✅ ONAYLANDI: Kredi Tahsis Edilebilir")
        st.markdown(f"**Karar Motoru:** {model_ismi}")
        st.markdown(
            "Müşterinin finansal profili ve geri ödeme kapasitesi algoritmalarımız tarafından **güvenilir** bulunmuştur. İlgili evrak sürecini başlatabilirsiniz.")
    else:
        st.error("### ❌ REDDEDİLDİ: Yüksek Risk Tespit Edildi")
        st.markdown(f"**Karar Motoru:** {model_ismi}")
        st.markdown(
            "Müşterinin gelir/borç oranı veya geçmiş kredi sicili bankamızın risk politikalarına **uymamaktadır**. Kredi tahsisi yapılamaz.")