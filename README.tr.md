# Makine Öğrenmesi Mini Projeleri

[English](README.md) · **Türkçe**

![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![scikit-learn 1.7](https://img.shields.io/badge/scikit--learn-1.7-F7931E)
![Jupyter notebooks](https://img.shields.io/badge/jupyter-notebooks-F37626)

Regresyon, sınıflandırma, kümeleme ve anomali tespiti üzerine scikit-learn, XGBoost ve LightGBM ile geliştirilmiş 21
makine öğrenmesi projesi. Her proje veri hazırlama, model eğitimi ve değerlendirme adımlarını içerir. Projelerin çoğunda
hiperparametre araması veya birden fazla modelin karşılaştırması da yer alır.

[Öne çıkan projeler](#öne-çıkan-projeler) · [Projeler](#projeler) · [Temel bulgular](#temel-bulgular) ·
[Teknolojiler](#teknolojiler) · [Kurulum](#kurulum) · [Veri setleri](#veri-setleri)

## Öne çıkan projeler

<table>
<tr>
<td width="33%" valign="top">
<a href="HousePriceAdvanced/SupervizedLearning_HousePrice.ipynb"><img src="assets/house-prices-shap.png" alt="Ev fiyatı modelinde en etkili yedi özelliğin SHAP değerleri"></a>
<b><a href="HousePriceAdvanced/SupervizedLearning_HousePrice.ipynb">Ev fiyatı tahmini</a></b><br>
Ames konut verisi üzerinde sekiz regresyon modelinin karşılaştırması. En iyi sonucu LightGBM verir (R² 0,908). SHAP analizine göre en etkili özellikler genel kalite ve yaşam alanıdır.
</td>
<td width="33%" valign="top">
<a href="IsolationForest/IsolationForest.ipynb"><img src="assets/fraud-anomaly-scores.png" alt="Normal ve sahte işlemlerin Isolation Forest skor dağılımı"></a>
<b><a href="IsolationForest/IsolationForest.ipynb">Kredi kartı dolandırıcılığı tespiti</a></b><br>
Sahte işlem oranı %0,17 olan 284.807 işlem. Isolation Forest, sahte işlemlerin %58'ini en anormal %1'lik dilimde toplar. Sınıf ağırlıklı XGBoost 0,89 precision ve 0,79 recall değerine ulaşır.
</td>
<td width="33%" valign="top">
<a href="KMeansClustering/KMeansClustering.ipynb"><img src="assets/customer-segments.png" alt="Yıllık gelir ve harcama skoruna göre beş müşteri segmenti"></a>
<b><a href="KMeansClustering/KMeansClustering.ipynb">Müşteri segmentasyonu</a></b><br>
Yıllık gelir ve harcama skoru üzerinde K-Means kümeleme. Dirsek yöntemi ve silhouette analizi beş segmente işaret eder.
</td>
</tr>
</table>

## Projeler

Tüm skorlar, eğitimde kullanılmayan test verisi üzerinde ölçülmüştür. Birden fazla modelin karşılaştırıldığı projelerde
en iyi skor gösterilir. Kümeleme projeleri silhouette skoru ile değerlendirilmiştir.

### Regresyon

| Proje | Yaklaşım | Veri seti | Satır | R² |
|---|---|---|---:|---:|
| [Ev fiyatı tahmini](HousePriceAdvanced/SupervizedLearning_HousePrice.ipynb) | Sekiz modelin karşılaştırması, SHAP | House Prices | 1.460 | 0,908 |
| [Elmas fiyatı tahmini](XGBoost/XGBoostRegression.ipynb) | XGBoost, rastgele arama | Diamonds | 53.940 | 0,980 |
| [Sigorta maliyeti tahmini](InsuranceCost) | Doğrusal modeller, polinom özellikler | Medical Cost | 1.338 | 0,836 |
| [California konut fiyatları](DecisionTree/DecisionTree.ipynb) | Karar ağacı, grid search | California Housing | 20.640 | 0,724 |
| [Ev enerji tüketimi](KNN_Algorithm/KNN_Algorithm.ipynb) | KNN regresyon | Sentetik | 1.000 | 0,916 |
| [Reklam harcaması ve satış](LinearRegression) | Doğrusal regresyon | Sentetik | 100 | 0,916 |
| [Antrenman saati ve performans](PolyRegressionAndPipeline) | Polinom regresyon, pipeline | Sentetik | 100 | 0,979 |
| [Düzenlileştirme karşılaştırması](Ridge-Lasso-ElasticNet/Ridge-Lasso-ElasticNet.ipynb) | Ridge, Lasso, ElasticNet | Sentetik | 100 | 0,957 |

Ev fiyatları logaritmik ölçekte modellenmiştir.

### Sınıflandırma

| Proje | Yaklaşım | Veri seti | Satır | Sonuç |
|---|---|---|---:|---|
| [Müşteri kaybı (churn) tahmini](XGBoost/XGBoostClassifier.ipynb) | XGBoost, grid search | Telco Customer Churn | 7.043 | Doğruluk 0,795, precision 0,69 |
| [SMS spam tespiti](NaiveBayesSmsSpamCollection) | Bag of words, Naive Bayes | SMS Spam Collection | 5.572 | Doğruluk 0,976, precision 0,95 |
| [Meme kanseri sınıflandırması](Breast_cancer_withSVM/Breast_cancer_withSVM.ipynb) | RBF çekirdekli SVM | Breast Cancer Wisconsin | 569 | Doğruluk 0,958 |
| [Kredi riski sınıflandırması](RandomForest/RandomForest.ipynb) | Random forest, rastgele arama | German Credit | 1.000 | Doğruluk 0,760 |
| [Diyabet tahmini](AdaboostClassifier/AdaboostClassifier.ipynb) | AdaBoost, KNN, random forest | Pima Indians Diabetes | 768 | Doğruluk 0,745 |
| [Titanic hayatta kalma tahmini](LightGBM/LightGBM.py) | LightGBM, rastgele arama | Titanic | 891 | Doğruluk 0,838 |
| [Kredi onayı](DecisionTree/DecisionTree.py) | Karar ağacı, grid search | Sentetik | 1.000 | ROC-AUC 0,881 |
| [Şarap sınıflandırması](KNN_Algorithm/KNN_Algorithm.ipynb) | KNN, grid search | Wine | 178 | Doğruluk 1,000 |
| [Iris sınıflandırması](Ir%C4%B1sMulticlass/Ir%C4%B1sMulticlass.ipynb) | Çok sınıflı lojistik regresyon | Iris | 150 | Doğruluk 1,000 |
| [Lojistik regresyon ile churn](LogisticRegHyperparameterTunning/LogisticregressionandHyperparameterTunning.ipynb) | Lojistik regresyon, grid search | Sentetik | 500 | Doğruluk 1,000 |

Doğruluğun 1,000 olduğu projelerde test setleri küçük ve kolay ayrılabilirdir (36, 30 ve 100 örnek).

### Kümeleme ve anomali tespiti

| Proje | Yaklaşım | Veri seti | Satır | Sonuç |
|---|---|---|---:|---|
| [Müşteri segmentasyonu](KMeansClustering/KMeansClustering.ipynb) | K-Means, dirsek yöntemi | Mall Customers | 200 | Silhouette 0,554 |
| [Hiyerarşik müşteri segmentasyonu](HierarcycalClustering/HierarchicalClustering.ipynb) | Hiyerarşik kümeleme, dendrogram | Mall Customers | 200 | Silhouette 0,558 |
| [Kredi kartı dolandırıcılığı tespiti](IsolationForest/IsolationForest.ipynb) | Isolation Forest, XGBoost | Credit Card Fraud | 284.807 | Precision 0,89, recall 0,79 |

## Temel bulgular

- **Özellik ölçekleme.** Girdilerin standartlaştırılması, RBF çekirdekli SVM'in meme kanseri verisindeki doğruluğunu
  0,881'den 0,958'e çıkarır.
- **Sınıf dengesizliği.** Dengesiz veride doğruluk tek başına yanıltıcıdır. German Credit verisinde random forest 0,760
  doğruluğa ulaşır, her örneği çoğunluk sınıfına atamak bile 0,730 verir.
- **Hiperparametre araması.** Kazanç probleme göre değişir. Rastgele arama, LightGBM'in Titanic verisindeki doğruluğunu
  0,810'dan 0,838'e çıkarır. Ev fiyatlarında ise grid search iyileşme sağlamaz (R² 0,906, varsayılan modelde 0,908).
- **Metin temsili.** Naive Bayes spam filtresinde kelime sayımı, TF-IDF'ten daha iyi sonuç verir (doğruluk 0,976, TF-IDF ile
  0,942).
- **Düzenlileştirme.** Lasso, sentetik veride etkisiz sekiz özelliğin tamamının katsayısını sıfıra indirir.
- **Küme kalitesi.** En belirgin segmentler yalnızca gelir ve harcama skoruyla elde edilir (silhouette 0,558). Yaş ve
  cinsiyet eklendiğinde skor 0,350'ye düşer.

## Teknolojiler

| Kategori | Araçlar |
|---|---|
| Dil ve ortam | Python 3.11, Jupyter |
| Veri işleme | pandas, NumPy, SciPy |
| Görselleştirme | Matplotlib, Seaborn |
| Makine öğrenmesi | scikit-learn, XGBoost, LightGBM |
| Model analizi | SHAP, kneed |

## Kurulum

```bash
git clone https://github.com/eyyupkln/ML-Mini-Projects.git
cd ML-Mini-Projects
python -m venv .venv
.venv\Scripts\activate            # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Titanic ve kredi onayı projeleri bağımsız betiklerdir:

```bash
python LightGBM/LightGBM.py
python DecisionTree/DecisionTree.py
```

## Veri setleri

| Veri seti | Kaynak | Erişim |
|---|---|---|
| House Prices | [Kaggle](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) | Depoda mevcut |
| Medical Cost | [Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance) | Depoda mevcut |
| Telco Customer Churn | [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) | Depoda mevcut |
| Mall Customers | [Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) | Depoda mevcut |
| Credit Card Fraud | [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), ULB Machine Learning Group | Depoda mevcut |
| SMS Spam Collection | [UCI](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | Çalışma anında indirilir |
| German Credit | [OpenML](https://www.openml.org/d/31) | Çalışma anında indirilir |
| Pima Indians Diabetes | [OpenML](https://www.openml.org/d/37) | Çalışma anında indirilir |
| California Housing | scikit-learn | Çalışma anında indirilir |
| Breast Cancer, Wine, Iris | scikit-learn | Kütüphaneyle gelir |
| Diamonds, Titanic | seaborn | Çalışma anında indirilir |

Sentetik veri setleri NumPy veya scikit-learn ile üretilmiştir.

## İletişim

Eyyüp Kalan · [LinkedIn](https://www.linkedin.com/in/eyyupklnn)
