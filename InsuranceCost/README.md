# Insurance Cost Prediction

**English** · [Türkçe](#türkçe)

Prediction of medical insurance charges from age, sex, BMI, number of children, smoking status and region.

**Dataset:** [Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance), 1,338 records, no
missing values.

### Method

1. `sex` and `smoker` are encoded as 0/1, and `region` is one-hot encoded.
2. The data is split 80/20 and the features are standardised.
3. Seven linear models are trained and compared by test R².
4. Linear regression is retrained on degree-3 polynomial features.

### Results

| Model | Test R² |
|---|---|
| Linear regression | 0.771 |
| Lasso / LassoCV | 0.771 / 0.772 |
| Ridge / RidgeCV | 0.771 / 0.771 |
| ElasticNet / ElasticNetCV | 0.688 / 0.130 |
| **Linear regression, polynomial features** | **0.836** |

### Discussion

- The linear model does not overfit (8 features, 1,070 training records), so Ridge and Lasso have little effect.
- Polynomial features improve the result because charges depend on interactions, such as smoking combined with a high BMI.
- `ElasticNetCV` performs poorly with its default settings. The smallest penalty in its search range is still too strong
  and shrinks the main coefficients (smoking, age, BMI) to about a tenth.

---

## Türkçe

Yaş, cinsiyet, vücut kitle indeksi (BMI), çocuk sayısı, sigara kullanımı ve bölge bilgilerinden sağlık sigortası
masrafının tahmini.

**Veri seti:** [Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance), 1.338 kayıt, eksik
değer yok.

### Yöntem

1. `sex` ve `smoker` 0/1 olarak kodlanır, `region` için one-hot encoding uygulanır.
2. Veri 80/20 oranında ayrılır ve özellikler standartlaştırılır.
3. Yedi doğrusal model eğitilir ve test R² değerleri karşılaştırılır.
4. Doğrusal regresyon, 3. dereceden polinom özelliklerle yeniden eğitilir.

### Sonuçlar

| Model | Test R² |
|---|---|
| Doğrusal regresyon | 0,771 |
| Lasso / LassoCV | 0,771 / 0,772 |
| Ridge / RidgeCV | 0,771 / 0,771 |
| ElasticNet / ElasticNetCV | 0,688 / 0,130 |
| **Doğrusal regresyon, polinom özellikler** | **0,836** |

### Değerlendirme

- Doğrusal model aşırı öğrenme göstermez (8 özellik, 1.070 eğitim kaydı), bu nedenle Ridge ve Lasso'nun etkisi sınırlıdır.
- Polinom özellikler sonucu iyileştirir, çünkü masraf, sigara kullanımı ile yüksek BMI'ın birleşimi gibi etkileşimlere
  bağlıdır.
- `ElasticNetCV` varsayılan ayarlarla zayıf sonuç verir. Arama aralığındaki en küçük ceza bile fazla güçlüdür ve temel
  katsayıları (sigara, yaş, BMI) yaklaşık onda birine indirir.
