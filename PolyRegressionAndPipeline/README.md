# Polynomial Regression with a scikit-learn Pipeline

**English** · [Türkçe](#türkçe)

Polynomial regression on a non-linear relationship between training hours and performance. All steps are combined in a
single `Pipeline`.

**Dataset:** 100 synthetic records, performance = 0.8 × hours² − 0.05 × hours³ + noise, for 0 to 10 hours.

### Method

```
PolynomialFeatures(degree=3) → StandardScaler → LinearRegression
```

The data is split 80/20. The pipeline is fitted on the training set and evaluated on both sets.

### Results

| Set | R² |
|---|---|
| Training | 0.969 |
| Test | 0.979 |

### Discussion

- Linear regression can model a curve when powers of the input are added as features.
- The pipeline fits the scaler on the training data only, which prevents leakage from the test set.
- The training and test scores are close, so there is no sign of overfitting.

---

## Türkçe

Antrenman saati ile performans arasındaki doğrusal olmayan ilişki üzerinde polinom regresyon. Tüm adımlar tek bir
`Pipeline` içinde birleştirilir.

**Veri seti:** 100 sentetik kayıt, performans = 0,8 × saat² − 0,05 × saat³ + gürültü, 0-10 saat aralığı.

### Yöntem

```
PolynomialFeatures(degree=3) → StandardScaler → LinearRegression
```

Veri 80/20 oranında ayrılır. Pipeline eğitim setiyle eğitilir ve her iki sette değerlendirilir.

### Sonuçlar

| Set | R² |
|---|---|
| Eğitim | 0,969 |
| Test | 0,979 |

### Değerlendirme

- Girdinin kuvvetleri özellik olarak eklendiğinde doğrusal regresyon bir eğriyi modelleyebilir.
- Pipeline, ölçekleyiciyi yalnızca eğitim verisiyle ayarlar ve test setinden bilgi sızmasını önler.
- Eğitim ve test skorları birbirine yakındır, aşırı öğrenme belirtisi yoktur.
