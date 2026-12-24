# SMS Spam Detection with Naive Bayes

**English** · [Türkçe](#türkçe)

Classification of text messages as spam or ham (legitimate) based on word counts.

**Dataset:** [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), 5,572 messages, 13% spam.
Downloaded at run time.

### Method

1. The labels are encoded as 0 (ham) and 1 (spam).
2. The data is split into 1,114 training and 4,458 test messages.
3. A `Pipeline` combines `CountVectorizer` (English stop words removed) with `MultinomialNB`.
4. `TfidfVectorizer` is evaluated as an alternative to `CountVectorizer`.

### Results

| Features | Accuracy | Precision (spam) | Recall (spam) |
|---|---|---|---|
| `CountVectorizer` | **0.976** | 0.95 | **0.87** |
| `TfidfVectorizer` | 0.942 | **1.00** | 0.57 |

### Discussion

- Word counts give the better overall result, even with only 1,114 training messages.
- TF-IDF produces no false positives but misses 43% of the spam messages. The choice between the two depends on the
  relative cost of each error.

---

## Türkçe

SMS mesajlarının kelime sayımlarına göre spam ve ham (normal) olarak sınıflandırılması.

**Veri seti:** [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), 5.572 mesaj, %13 spam.
Çalışma sırasında indirilir.

### Yöntem

1. Etiketler 0 (ham) ve 1 (spam) olarak kodlanır.
2. Veri 1.114 eğitim ve 4.458 test mesajına ayrılır.
3. `Pipeline`, `CountVectorizer` (İngilizce stop word'ler çıkarılmış) ile `MultinomialNB` modelini birleştirir.
4. `CountVectorizer` yerine alternatif olarak `TfidfVectorizer` değerlendirilir.

### Sonuçlar

| Özellikler | Doğruluk | Precision (spam) | Recall (spam) |
|---|---|---|---|
| `CountVectorizer` | **0,976** | 0,95 | **0,87** |
| `TfidfVectorizer` | 0,942 | **1,00** | 0,57 |

### Değerlendirme

- Yalnızca 1.114 eğitim mesajıyla bile genel olarak daha iyi sonucu kelime sayımı verir.
- TF-IDF hiçbir normal mesajı spam olarak işaretlemez, ancak spam mesajların %43'ünü kaçırır. İki yöntem arasındaki
  seçim, hangi hatanın daha maliyetli olduğuna bağlıdır.
