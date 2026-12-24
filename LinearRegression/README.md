# Linear Regression: Advertising Spend and Sales

**English** · [Türkçe](#türkçe)

Linear regression on synthetic advertising data. The formula that generates the data is known, so the learned
coefficients can be compared with the true effects.

**Dataset:** 100 synthetic records, sales = 0.5 × TV + 1.2 × radio + 0.1 × newspaper + noise.

### Method

1. The data is split 80/20 and the features are standardised.
2. A `LinearRegression` model is trained.
3. The model is evaluated with R², MAE and RMSE, and the residuals are plotted.
4. The sales of a new campaign are predicted as an example.

### Results

| Metric | Test set |
|---|---|
| R² | 0.916 |
| MAE | 4.85 |
| RMSE | 5.53 |

### Discussion

The learned coefficients are consistent with the generating formula. On standardised features they are 23.3 (TV), 11.7
(radio) and 0.6 (newspaper), compared with true effects of 25, 12 and 0.5 per standard deviation.

---

## Türkçe

Sentetik reklam verisi üzerinde doğrusal regresyon. Veriyi üreten formül bilindiği için öğrenilen katsayılar gerçek
etkilerle karşılaştırılabilir.

**Veri seti:** 100 sentetik kayıt, satış = 0,5 × TV + 1,2 × radyo + 0,1 × gazete + gürültü.

### Yöntem

1. Veri 80/20 oranında ayrılır ve özellikler standartlaştırılır.
2. `LinearRegression` modeli eğitilir.
3. Model R², MAE ve RMSE ile değerlendirilir, artıkların (residual) dağılımı çizilir.
4. Örnek olarak yeni bir kampanyanın satışı tahmin edilir.

### Sonuçlar

| Metrik | Test seti |
|---|---|
| R² | 0,916 |
| MAE | 4,85 |
| RMSE | 5,53 |

### Değerlendirme

Öğrenilen katsayılar, veriyi üreten formülle uyumludur. Standartlaştırılmış özelliklerde katsayılar 23,3 (TV), 11,7
(radyo) ve 0,6 (gazete), bir standart sapmalık gerçek etkiler ise 25, 12 ve 0,5'tir.
