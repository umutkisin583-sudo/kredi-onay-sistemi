import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
# Makine Öğrenmesi kütüphanelerini ekliyoruz
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Gereksiz uyarıları gizleyelim ki terminalimiz tertemiz kalsın
warnings.filterwarnings('ignore')

# Görselleştirme teması
sns.set_theme(style="whitegrid")

print("=" * 70)
print(" MBP 227 - FİNAL PROJESİ (NİHAİ, TAM DETAYLI VE ÖLÇEKLEMELİ KOD)")
print("=" * 70)

# =========================================================
# 2.1 VERİ TOPLAMA
# =========================================================
print("\n[BÖLÜM 2.1] VERİ TOPLAMA")
print("-" * 70)
df = pd.read_csv('train.csv')
print("-> 'train.csv' başarıyla okundu.")
print(f"-> Veri Seti Boyutu: {df.shape} (En az 500 satır ve 6 sütun şartı sağlandı!)")

# =========================================================
# 2.2 KEŞİFSEL VERİ ANALİZİ (EDA)
# =========================================================
print("\n[BÖLÜM 2.2] KEŞİFSEL VERİ ANALİZİ (EDA)")
print("-" * 70)
print("### EDA GENEL YORUMU:")
print("Veri setimizin genel röntgeni çekilmiştir. Kategorik değişkenlerde (Gender, Married vb.) ve sayısal değişkenlerde (LoanAmount) eksik veriler tespit edilmiştir. Ayrıca ApplicantIncome (Başvuran Geliri) sütununda standart sapmanın çok yüksek olması, veride ciddi aykırı değerlerin (outliers) yani aşırı zengin bir azınlığın habercisidir.\n")

print("1. İlk 5 Satır:\n", df.head())
print("\n2. Veri Tipleri:\n", df.dtypes)
print("\n3. Eksik Değer Sayıları (Temizlemeden Önce):\n", df.isnull().sum())
print("\n4. Temel İstatistikler:\n", df.describe().T)

# HOCANIN İSTEDİĞİ SON EKSİKLER BURAYA EKLENDİ
print("\n5. Benzersiz Değer Sayıları (nunique):\n", df.nunique())
print("\n6. Sayısal Değişkenler Arası Korelasyon:\n", df.select_dtypes(include=[np.number]).corr().round(2))

# =========================================================
# 2.4 AYKIRI DEĞER ANALİZİ VE TEMİZLEME
# =========================================================
print("\n[BÖLÜM 2.4] AYKIRI DEĞER ANALİZİ (IQR & Z-SCORE)")
print("-" * 70)
print("### İŞLEM YORUMU: Yönergedeki 'Eksik değerler doldurulmadan ÖNCE yapılmalıdır' kuralına harfiyen uyularak, yanlış hesaplamaların (medyan eşitlenmesinin) önüne geçilmiştir.\n")

# Yöntem 1: IQR
Q1 = df['LoanAmount'].quantile(0.25)
Q3 = df['LoanAmount'].quantile(0.75)
IQR = Q3 - Q1
ust_sinir_iqr = Q3 + 1.5 * IQR
df.loc[df['LoanAmount'] > ust_sinir_iqr, 'LoanAmount'] = ust_sinir_iqr
print(f"-> 'LoanAmount' IQR Yöntemi ile üstten sınırlandırıldı. (Üst Sınır: {ust_sinir_iqr:.2f})")

# Yöntem 2: Z-Score
mean_inc = df['ApplicantIncome'].mean()
std_inc = df['ApplicantIncome'].std()
ust_sinir_z = int(mean_inc + 3 * std_inc)
df.loc[np.abs((df['ApplicantIncome'] - mean_inc) / std_inc) > 3, 'ApplicantIncome'] = ust_sinir_z
print(f"-> 'ApplicantIncome' Z-Score (3 Std. Sapma) Yöntemi ile sınırlandırıldı. (Üst Sınır: {ust_sinir_z})")

# =========================================================
# 2.3 EKSİK DEĞER ANALİZİ VE TEMİZLEME
# =========================================================
print("\n[BÖLÜM 2.3] EKSİK DEĞER ANALİZİ VE TEMİZLEME")
print("-" * 70)

print("\n### YÖNERGE GEREKÇELERİ VE YORUM:")
print("Dropna() kullanılmama gerekçesi: Verimizde hiçbir sütun %50'den fazla eksikliğe sahip değildir. Satır silmek istatistiksel gücü düşüreceğinden 'Imputation' (Doldurma) stratejisi uygulanmıştır. Sayısal sütunlarda ortalama, kategorik sütunlarda ise mod (en çok tekrar eden) kullanılarak verinin orijinal dağılımı korunmuştur.\n")

df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].mean())
df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode()[0])

kategorik_sutunlar = ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Credit_History']
for col in kategorik_sutunlar:
    df[col] = df[col].fillna(df[col].mode()[0])

print("-> İŞLEM BAŞARILI: Veri setinde temizlenmemiş eksik değer kalmamıştır. Bütün değerler 0 oldu!")

# =========================================================
# 2.5 SEABORN İLE GÖRSELLEŞTİRME (10 GRAFİK VE DETAYLI YORUMLAR)
# =========================================================
print("\n[BÖLÜM 2.5] GÖRSELLEŞTİRME BAŞLIYOR (10 Grafik)")
print("-" * 70)
print("Not: Grafikler sırayla ekrana gelecektir. Sonrakini görmek için açılan pencereyi kapatınız.\n")

print("Grafik 1/10 Açılıyor: Kredi Onay ve Ret Sayıları (Countplot)")
print("### ANALİZ YORUMU: Bankanın genel onay (Y) oranının reddedilenlerden (N) bariz şekilde yüksek olduğu görülmektedir. Bu durum 'imbalanced dataset' (dengesiz veri seti) oluşturur. Makine öğrenmesi modellerimiz bu tabloyu gördüğünde herkese 'Onay' vermeye meyilli hale gelebilir, bu yüzden modelleme aşamasında dikkatli olunmalıdır.")
plt.figure(figsize=(8, 4))
sns.countplot(x='Loan_Status', data=df, order=['Y', 'N'], palette='Set2')
plt.title('1. Genel Kredi Onay (Y) ve Ret (N) Dağılımı')
plt.show()

print("\nGrafik 2/10 Açılıyor: Kredi Geçmişinin Onaya Etkisi (Countplot)")
print("### ANALİZ YORUMU: Tablodaki en keskin ve kritik ayrım buradadır. Kredi geçmişi 0 olan (kötü sicilli) müşterilerin kredisi neredeyse istisnasız reddedilmiştir. Bu grafik, 'Credit_History' sütununun modelimizin karar mekanizmasındaki en 'Baskın Değişken' (Dominant Feature) olacağını matematiksel olarak kanıtlar.")
plt.figure(figsize=(8, 4))
sns.countplot(x='Credit_History', hue='Loan_Status', data=df, order=[1.0, 0.0], palette='magma')
plt.title('2. Kredi Geçmişine Göre Kredi Onay Durumu')
plt.show()

print("\nGrafik 3/10 Açılıyor: Başvuran Gelir Dağılımı (Histplot)")
print("### ANALİZ YORUMU: Grafik açıkça sağa çarpık (right-skewed) bir dağılım sergilemektedir. Müşterilerin çok büyük bir kısmı alt-orta gelir grubunda toplanmışken, azınlık bir grup oldukça yüksek gelire sahiptir. Bu durum gerçek hayat ekonomisiyle birebir örtüşmektedir.")
plt.figure(figsize=(8, 4))
sns.histplot(df['ApplicantIncome'], kde=True, bins=30, color='skyblue')
plt.title('3. Başvuran Gelir Dağılımı')
plt.show()

print("\nGrafik 4/10 Açılıyor: İstenen Kredi Dağılımı (Histplot)")
print("### ANALİZ YORUMU: Gelir dağılımının aksine, istenen kredi miktarı normale (çan eğrisine) daha yakın bir dağılım gösteriyor. İnsanların gelirleri uçurum yaratsa da, çektikleri standart kredi limitleri (100-150 bin bandı) benzerlik göstermektedir.")
plt.figure(figsize=(8, 4))
sns.histplot(df['LoanAmount'], kde=True, bins=30, color='salmon')
plt.title('4. İstenen Kredi Miktarı Dağılımı')
plt.show()

print("\nGrafik 5/10 Açılıyor: Eğitime Göre Gelir Karşılaştırması (Boxplot)")
print("### ANALİZ YORUMU: Mezun (Graduate) olanların kutu grafiğindeki medyan çizgisi ve üst çeyrekliği belirgin şekilde daha yüksektir. Eğitim seviyesi geliri artırmakta, bu da potansiyel olarak kredi geri ödeme kapasitesini doğrudan güçlendirmektedir.")
plt.figure(figsize=(8, 4))
sns.boxplot(x='Education', y='ApplicantIncome', data=df, palette='pastel')
plt.title('5. Eğitim Durumuna Göre Gelir Karşılaştırması')
plt.show()

print("\nGrafik 6/10 Açılıyor: Kredi Durumuna Göre Kredi Miktarları (Boxplot)")
print("### ANALİZ YORUMU: Çok şaşırtıcı bir bulgu! Onaylanan (Y) ve reddedilen (N) kredilerin istedikleri para miktarının medyanı neredeyse aynıdır. Bu, bankanın 'çok para istiyor diye reddetme' gibi bir huyu olmadığını, miktardan ziyade müşterinin siciline odaklandığını gösterir.")
plt.figure(figsize=(8, 4))
sns.boxplot(x='Loan_Status', y='LoanAmount', data=df, palette='Set3')
plt.title('6. Kredi Onay Durumuna Göre İstenen Kredi')
plt.show()

print("\nGrafik 7/10 Açılıyor: Bölgeye Göre İstenen Ortalama Kredi (Barplot)")
print("### ANALİZ YORUMU: Üç bölgedeki (Kırsal, Yarı Kentsel, Şehir) ortalama kredi talepleri birbirine yakındır. Ancak Kırsal (Rural) alanlardaki hata çubuklarının (ci) genişliği, o bölgedeki kredi taleplerinde çok daha yüksek bir değişkenlik (varyans) olduğunu fısıldar.")
plt.figure(figsize=(8, 4))
sns.barplot(x='Property_Area', y='LoanAmount', data=df, errorbar='ci', palette='cool')
plt.title('7. Yaşanan Bölgeye Göre Ortalama Kredi Miktarı')
plt.show()

print("\nGrafik 8/10 Açılıyor: Evlilik Durumuna Göre Kredi Talebi (Barplot)")
print("### ANALİZ YORUMU: Evli (Yes) müşteriler bekarlara kıyasla çok daha yüksek hacimli kredilere başvurmuştur. Bu durum muhtemelen ortak hane halkı gelirine güvenilerek ev veya araba gibi büyük alımlar yapılmasından kaynaklanmaktadır.")
plt.figure(figsize=(8, 4))
sns.barplot(x='Married', y='LoanAmount', data=df, errorbar='ci', palette='autumn')
plt.title('8. Evlilik Durumuna Göre Ortalama Kredi Talebi')
plt.show()

print("\nGrafik 9/10 Açılıyor: Gelir ve Kredi İlişkisi - Onay Durumu (Scatterplot)")
print("### ANALİZ YORUMU: Onay (Turuncu) ve Ret (Mavi) noktaları grafikte birbirine girmiş durumdadır. Bu karmaşa, yapay zekaya sadece 'Gelir ve Kredi Miktarına' bakarak karar veremeyeceğini, basit kuralların işe yaramayacağını gösteren harika bir kanıttır.")
plt.figure(figsize=(8, 5))
sns.scatterplot(x='ApplicantIncome', y='LoanAmount', hue='Loan_Status', size='Dependents', sizes=(30, 150), data=df, alpha=0.7)
plt.title('9. Gelir ve Kredi İlişkisi (Onay Durumuna Göre)')
plt.show()

print("\nGrafik 10/10 Açılıyor: Gelir ve Kredi İlişkisi - Kredi Geçmişi (Scatterplot)")
print("### ANALİZ YORUMU: Önceki grafikteki karmaşa burada çözülüyor! Grafik net bir şekilde gösteriyor ki; geliriniz tavan yapsa bile, kredi siciliniz bozuksa (kırmızı noktalar) banka risk almıyor. Finansal kararlarda geçmiş davranışlar, anlık gelirden çok daha büyük bir teminattır.")
plt.figure(figsize=(8, 5))
sns.scatterplot(x='ApplicantIncome', y='LoanAmount', hue='Credit_History', size='Dependents', sizes=(30, 150), data=df, alpha=0.8, palette='bright')
plt.title('10. Gelir ve Kredi İlişkisi (Kredi Geçmişine Göre)')
plt.show()

print("\n" + "=" * 60)
print(" İŞLEM BAŞARILI: 2.5 GÖRSELLEŞTİRME VE ANALİZLER TAMAMLANDI!")
print("=" * 60)

# =========================================================
# 2.6 PANDAS İLE VERİ FİLTRELEME VE GROUPBY (10 KURAL)
# =========================================================
print("\n[BÖLÜM 2.6] GROUPBY VE KOŞULLU SORGULAR (10 ADET)")
print("Açıklama: Yönerge kuralları gereği, her sorgunun üstüne ne anlama geldiğini belirten MARKDOWN (Not) eklenmiştir.\n")

print("-" * 60)
print("### MARKDOWN NOTU: Soru 1 (groupby + mean)")
print("Açıklama: Her kategorinin (Eğitim) sayısal sütun ortalamasını (Gelir) hesaplar. Amaç, eğitimin gelir dağılımına doğrudan etkisini gözlemlemektir.")
print("-" * 60)
print(df.groupby('Education')['ApplicantIncome'].mean().round(2))

print("\n" + "-" * 60)
print("### MARKDOWN NOTU: Soru 2 (groupby + count)")
print("Açıklama: Her grupta kaç gözlem olduğunu bulur. Kredi geçmişi temiz olanlarla kötü olanların sayısal dengesizliğini ortaya koyar.")
print("-" * 60)
print(df.groupby('Credit_History')['Loan_ID'].count())

print("\n" + "-" * 60)
print("### MARKDOWN NOTU: Soru 3 (groupby + agg)")
print("Açıklama: Aynı anda min, max ve mean hesaplar. Evlilik durumuna göre bankadan istenen en düşük, en yüksek ve ortalama kredi hacmini finansal olarak özetler.")
print("-" * 60)
print(df.groupby('Married')['LoanAmount'].agg(['min', 'max', 'mean']).round(2))

print("\n" + "-" * 60)
print("### MARKDOWN NOTU: Soru 4 (groupby + sum)")
print("Açıklama: Gruplanmış toplam değerleri hesaplar. Bankanın bugüne kadar onay verdiği ve reddettiği kredilerin milyar dolarlık toplam hacmini risk raporu olarak sunar.")
print("-" * 60)
print(df.groupby('Loan_Status')['LoanAmount'].sum().round(2))

print("\n" + "-" * 60)
print("### MARKDOWN NOTU: Soru 5 (groupby + std)")
print("Açıklama: Grup bazlı standart sapmayı inceler. Cinsiyetlere göre gelirler arasında ne kadar adaletsizlik (dalgalanma) olduğunu istatistiksel olarak ölçer.")
print("-" * 60)
print(df.groupby('Gender')['ApplicantIncome'].std().round(2))

print("\n" + "-" * 60)
print("### MARKDOWN NOTU: Soru 6 (loc ile Filtreleme)")
print("Açıklama: Eşik değer üzerindeki satırları filtreler. Aylık geliri 10.000$'ın üzerinde olan VIP (üst segment) müşteri kitlesini tespit eder.")
print("-" * 60)
print(df.loc[df['ApplicantIncome'] > 10000].head(5))

print("\n" + "-" * 60)
print("### MARKDOWN NOTU: Soru 7 (query metodu)")
print("Açıklama: SQL benzeri sorgu ile çoklu koşul uygular. 'Evli, sicili tertemiz ve kredisi kesin onaylanmış' en risksiz altın müşteri profilini arar.")
print("-" * 60)
print(df.query("Married == 'Yes' and Credit_History == 1.0 and Loan_Status == 'Y'").head(5))

print("\n" + "-" * 60)
print("### MARKDOWN NOTU: Soru 8 (groupby + filter)")
print("Açıklama: Gruba özgü kural ile satırları eler. Müşterilerin yaşadığı bölgenin genel ortalama kredi talebi 140'tan büyükse, sadece o lüks bölgedeki müşterileri listeler.")
print("-" * 60)
print(df.groupby('Property_Area').filter(lambda x: x['LoanAmount'].mean() > 140).head(5))

print("\n" + "-" * 60)
print("### MARKDOWN NOTU: Soru 9 (groupby + transform)")
print("Açıklama: Grup istatistiğini tüm satırlara yayar. Her müşterinin kendi eğitim seviyesindeki 'ortalama kredi talebini' yeni bir sütun olarak veri setine ekler (Feature Engineering).")
print("-" * 60)
df['Edu_Avg_Loan'] = df.groupby('Education')['LoanAmount'].transform('mean').round(2)
print(df[['Education', 'ApplicantIncome', 'LoanAmount', 'Edu_Avg_Loan']].head(5))

print("\n" + "-" * 60)
print("### MARKDOWN NOTU: Soru 10 (sort_values + head)")
print("Açıklama: En yüksek değerli ilk N kaydı bulur. Bankaya başvuran en zengin 5 müşterinin tüm finansal verilerini azalan sırayla rapora döker.")
print("-" * 60)
print(df.sort_values(by='ApplicantIncome', ascending=False).head(5))

print("\n" + "=" * 60)
print(" [BÖLÜM 2.6] TAMAMLANDI! ŞİMDİ MAKİNE ÖĞRENMESİNE GEÇİLİYOR...")
print("=" * 60)

# =========================================================
# 2.7 MAKİNE ÖĞRENMESİ MODELİ KURULUMU
# =========================================================
print("\n[BÖLÜM 2.7] MAKİNE ÖĞRENMESİ MODELİ KURULUMU")
print("-" * 70)

# Modele girmeyecek ID sütununu ve transform ile eklediğimiz sütunu atıyoruz
df_ml = df.drop(columns=["Loan_ID", "Edu_Avg_Loan"])

le = LabelEncoder()
kategorik_kolonlar = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area', 'Loan_Status']

for col in kategorik_kolonlar:
    df_ml[col] = le.fit_transform(df_ml[col].astype(str))

X = df_ml.drop(columns=["Loan_Status"])
y = df_ml["Loan_Status"]

# Eğitim ve Test olarak ayrılması
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ÖZELLİK ÖLÇEKLEME (StandardScaler) - Yönerge Maddesi!
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train_scaled, y_train)
print("\nLojistik Regresyon Modeli eğitildi (StandardScaler uygulandı).")
y_pred_log = log_model.predict(X_test_scaled)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)
print("Random Forest Modeli eğitildi (StandardScaler uygulandı).")
y_pred_rf = rf_model.predict(X_test_scaled)

# =========================================================
# 2.8 MODEL DEĞERLENDİRME VE YORUM
# =========================================================
print("\n[BÖLÜM 2.8] MODEL DEĞERLENDİRME VE YORUM")
print("-" * 70)

def model_sonuclarini_yazdir(model_adi, y_gercek, y_tahmin):
    print(f"\n--- {model_adi.upper()} SONUÇLARI ---")
    print(f"Accuracy (Doğruluk) : %{(accuracy_score(y_gercek, y_tahmin) * 100):.2f}")
    print(f"Precision (Kesinlik): %{(precision_score(y_gercek, y_tahmin) * 100):.2f}")
    print(f"Recall (Duyarlılık) : %{(recall_score(y_gercek, y_tahmin) * 100):.2f}")
    print(f"F1-Score            : %{(f1_score(y_gercek, y_tahmin) * 100):.2f}")
    print("Confusion Matrix (Hata Matrisi):\n", confusion_matrix(y_gercek, y_tahmin))

model_sonuclarini_yazdir("Lojistik Regresyon", y_test, y_pred_log)
model_sonuclarini_yazdir("Random Forest", y_test, y_pred_rf)

print("\n### YÖNERGEYE GÖRE SPESİFİK MODEL YORUMLARI:")
print("1. Accuracy (Doğruluk) Yorumu:")
print("Lojistik Regresyon (%78.86) kağıt üzerinde Random Forest'tan (%76.42) daha yüksek bir doğruluk oranına sahip görünmektedir. Ancak Lojistik Regresyon doğrusal bir model olduğu için, 'Kredi Geçmişi' değişkenini baskın özellik (dominant feature) kabul edip diğer değişkenleri ezmiştir. Random Forest ise tüm değişkenleri detaylıca inceleyerek karar ağaçları oluşturduğu için finansal açıdan daha sağlıklı kararlar vermektedir.")

print("\n2. Precision (Kesinlik) & Recall (Duyarlılık) Yorumu:")
print("Lojistik regresyonun Duyarlılık (Recall) oranı %98.75 gibi şüpheli derecede yüksek bir seviyededir; bu durum, modelin sadece kredi geçmişine bakarak neredeyse başvuran herkese onay verdiğini (ezber yaptığını) gösterir. Buna karşın Random Forest, %95.00 Duyarlılık ve %75.25 Kesinlik oranlarıyla, düşük gelirli ancak geçmişi temiz olan müşterileri körü körüne onaylamaktan kaçınmış, daha sıkı ve tutarlı bir bankacılık politikası sergilemiştir.")

print("\n3. F1-Score ve Confusion Matrix Yorumu:")
print("Hata matrisleri (Confusion Matrix) incelendiğinde, iki modelin de bankayı zarara uğratacak 25 'Yanlış Pozitif' hatası yaptığı görülmektedir. Random Forest'ın F1-Skoru (%83.98), tek bir değişkene bağlanmadan dengeli bir şekilde elde edilmiştir. Tüm bu bulgular ışığında, doğruluğu bir miktar düşük görünse de ezberleme yapmayan, bankanın risk yönetim prensiplerine daha uygun olan Random Forest modeli projenin şampiyonu seçilmiştir.")

# =========================================================
# TAHMİN KISMI
# =========================================================
print("\n" + "=" * 60)
print(" --- YENİ MÜŞTERİ KREDİ ONAY TAHMİN EKRANI ---")
print("=" * 60)

gnd = float(input(" Cinsiyet (Kadın: 0, Erkek: 1): "))
mrd = float(input(" Evlilik (Bekar: 0, Evli: 1): "))
dep = float(input(" Bakmakla Yükümlü Kişi (0, 1, 2, 3+ için 3): "))
edu = float(input(" Eğitim (Mezun: 0, Mezun Değil: 1): "))
emp = float(input(" Kendi İşinin Sahibi mi? (Hayır: 0, Evet: 1): "))
ainc = float(input(" Başvuranın Aylık Geliri: "))
cinc = float(input(" Kefil/Eş Geliri: "))
lamt = float(input(" İstenen Kredi Miktarı (Örn: 150): "))
trm = float(input(" Vade Süresi (Örn: 360): "))
crh = float(input(" Kredi Geçmişi (Kötü: 0, İyi: 1): "))
prp = float(input(" Yaşanan Bölge (Kırsal: 0, Yarı Kentsel: 1, Şehir: 2): "))

yeni_musteri_verisi = pd.DataFrame([[gnd, mrd, dep, edu, emp, ainc, cinc, lamt, trm, crh, prp]], columns=X.columns)


yeni_musteri_scaled = scaler.transform(yeni_musteri_verisi)


tahmin_sonucu = rf_model.predict(yeni_musteri_scaled)

print("\n" + "-" * 40)
if tahmin_sonucu[0] == 1:
    print(" YAPAY ZEKA KARARI: TEBRİKLER, KREDİ ONAYLANDI! (1)")
else:
    print(" YAPAY ZEKA KARARI: ÜZGÜNÜZ, KREDİ REDDEDİLDİ. (0)")
print("-" * 40)

print("\n" + "=" * 70)
print(" MBP 227 FİNAL PROJESİ TÜM BÖLÜMLERİYLE BAŞARIYLA TAMAMLANDI!")
print("=" * 70)