# MBP 227 - Kredi Risk Analizi ve Makine Öğrenmesi Motoru 

Bu proje, bankacılık verilerini kullanarak müşteri kredi başvuru süreçlerindeki riskleri analiz eden ve komut satırı (CLI) üzerinden çalışan kapsamlı bir makine öğrenmesi uygulamasıdır. Proje, ham verinin temizlenmesinden yapay zeka modelinin canlı tahmin yapmasına kadar uçtan uca bir Veri Bilimi (Data Science) boru hattı (pipeline) sunmaktadır.

##  Proje Adımları ve Özellikler

* **Keşifsel Veri Analizi (EDA):** Veri setinin yapısal incelenmesi ve istatistiksel özetlerin çıkarılması.
* **Aykırı Değer Analizi (Outlier Handling):** `LoanAmount` sütunu için IQR yöntemi, `ApplicantIncome` sütunu için Z-Score (3 Standart Sapma) yöntemi ile ekstrem değerlerin filtrelenmesi.
* **Eksik Veri Doldurma (Imputation):** Sayısal verilerde ortalama (mean), kategorik verilerde mod (mode) kullanılarak veri kaybının (satır silmenin) önüne geçilmesi.
* **Veri Görselleştirme:** Seaborn ve Matplotlib kullanılarak finansal ilişkileri, gelir dağılımlarını ve kredi geçmişi etkilerini kanıtlayan 10 farklı grafik ve analitik yorumları.
* **Veri Manipülasyonu:** Pandas `groupby`, `query`, `filter` ve `transform` fonksiyonları ile yazılmış 10 farklı ileri düzey iş kuralı sorgusu.
* **Makine Öğrenmesi (Model Training):** 
  * Verilerin `StandardScaler` ile ölçeklendirilmesi.
  * *Lojistik Regresyon* ve *Random Forest Classifier* modellerinin eğitilmesi.
  * Accuracy, Precision, Recall, F1-Score ve Confusion Matrix metrikleri ile detaylı model karşılaştırması.
* **Canlı Tahmin Motoru (CLI):** Terminal üzerinden girilen yeni müşteri verilerine göre anlık kredi onay/ret kararı üreten interaktif yapay zeka arayüzü.

## ️ Kullanılan Teknolojiler

* **Dil:** Python
* **Veri İşleme:** Pandas, NumPy
* **Görselleştirme:** Matplotlib, Seaborn
* **Makine Öğrenmesi:** Scikit-learn (sklearn)

##  Kurulum ve Çalıştırma

Projeyi kendi bilgisayarınızda çalıştırmak için aşağıdaki adımları izleyebilirsiniz:

1. **Projeyi Klonlayın:**
   ```bash
   git clone [https://github.com/umutkisin583-sudo/Final-Kredi-Risk.git](https://github.com/umutkisin583-sudo/Final-Kredi-Risk.git)
   cd Final-Kredi-Risk