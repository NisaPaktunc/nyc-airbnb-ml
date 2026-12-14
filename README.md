# NYC Airbnb 2019 — Bir Veri Kümesi, Üç Problem

BMM4111 Makine Öğrenmesi dönem ödevi (Balıkesir Üniversitesi, Bilgisayar Mühendisliği).

Aynı veri kümesi üzerinde üç farklı öğrenme görevi:

| Görev | Hedef | Yöntemler |
|---|---|---|
| Sınıflandırma | `room_type` (tüm ev / özel oda / paylaşımlı oda) | Baseline (en sık sınıf), Random Forest, Yapay Sinir Ağı (MLP) |
| Regresyon | `price` (gecelik fiyat, dolar) | Baseline (ortalama), Doğrusal Regresyon, Random Forest, MLP |
| Kümeleme | — (gözetimsiz) | K-Means; küme sayısı dirsek yöntemi + silhouette ile |

## Veri kaynağı

**New York City Airbnb Open Data (2019)** — Kaggle
https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data

48.895 ilan, 16 sütun (sayısal + kategorik). Veri depoya eklenmemiştir; defterler veriyi `kagglehub` ile Kaggle'dan otomatik indirir.

## Defterler

Önerilen çalıştırma sırası:

| # | Defter | İçerik | Colab |
|---|---|---|---|
| 1 | `01_veri_tanima.ipynb` | Veriyi tanıma: tipler, eksik / aykırı / tutarsız değerler, hedef dağılımları | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NisaPaktunc/nyc-airbnb-ml/blob/main/01_veri_tanima.ipynb) |
| 2 | `02_temizlik_bolme.ipynb` | Kural tabanlı temizlik, stratified train/test bölme, ön işleme pipeline'ı, sızıntı kontrolü | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NisaPaktunc/nyc-airbnb-ml/blob/main/02_temizlik_bolme.ipynb) |
| 3 | `03_siniflandirma.ipynb` | `room_type` sınıflandırması, CV ile model seçimi, ANN mimari denemesi, karmaşıklık matrisi | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NisaPaktunc/nyc-airbnb-ml/blob/main/03_siniflandirma.ipynb) |
| 4 | `04_regresyon.ipynb` | `price` regresyonu, log dönüşümü, MAE / MSE / RMSE / R² / MAPE, gerçek–tahmin grafiği | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NisaPaktunc/nyc-airbnb-ml/blob/main/04_regresyon.ipynb) |
| 5 | `05_kumeleme.ipynb` | K-Means kümeleme, dirsek + silhouette, kümelerin yorumu ve haritası | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NisaPaktunc/nyc-airbnb-ml/blob/main/05_kumeleme.ipynb) |
| 6 | `06_sizinti_deney_tasarimi.ipynb` | Veri sızıntısı senaryosu ve yeniden üretilebilirlik kontrolü | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NisaPaktunc/nyc-airbnb-ml/blob/main/06_sizinti_deney_tasarimi.ipynb) |

Her defter bağımsız çalışır (veriyi kendisi indirir ve aynı temizlik/bölme adımlarını uygular).

## Çalıştırma

1. Yukarıdaki tablodan bir defterin **Open in Colab** düğmesine tıklayın.
2. Colab'da **Çalışma zamanı → Tümünü çalıştır** (*Runtime → Run all*).
3. Veri Kaggle'dan otomatik iner. İnmezse Kaggle sayfasından `AB_NYC_2019.csv` dosyasını indirip Colab'ın sol panelinden (📁) yükleyin ve defteri yeniden çalıştırın.

Gerekli kütüphaneler Colab'da hazır gelir: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `kagglehub`.
Yerelde çalıştırmak için: `pip install pandas numpy scikit-learn matplotlib kagglehub jupyter`

## Deney tasarımı

- **Temizlik:** yalnızca sabit kurallar (fiyat > 0 ve ≤ 1000 dolar, `minimum_nights` ≤ 365); veriden hesaplanan eşik yok.
- **Bölme:** %80 eğitim / %20 test, `room_type`'a göre stratified; sınıflandırma ve regresyonda aynı bölme.
- **Sızıntı önleme:** tüm ön işleme (doldurma, ölçekleme, one-hot) `Pipeline` içinde → yalnızca eğitim verisinden (CV'de her katın eğitim kısmından) öğrenilir. Bir görevin hedefi diğer görevlerde özellik olarak kullanılmaz.
- **Model seçimi:** yalnızca eğitim kümesinde 5 katlı çapraz doğrulama; test kümesi yalnızca son değerlendirmede bir kez kullanılır.
- **Yeniden üretilebilirlik:** tüm rastgele adımlarda `random_state = 42`.
