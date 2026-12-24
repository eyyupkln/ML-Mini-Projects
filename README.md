# Machine Learning Mini Projects

**English** · [Türkçe](README.tr.md)

![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![scikit-learn 1.7](https://img.shields.io/badge/scikit--learn-1.7-F7931E)
![Jupyter notebooks](https://img.shields.io/badge/jupyter-notebooks-F37626)

A collection of 21 machine learning projects covering regression, classification, clustering and anomaly detection,
built with scikit-learn, XGBoost and LightGBM. Each project includes data preparation, model training and evaluation;
most also include a hyperparameter search or a comparison of several models.

[Highlights](#highlights) · [Projects](#projects) · [Key findings](#key-findings) · [Tech stack](#tech-stack) ·
[Getting started](#getting-started) · [Datasets](#datasets)

## Highlights

<table>
<tr>
<td width="33%" valign="top">
<a href="HousePriceAdvanced/SupervizedLearning_HousePrice.ipynb"><img src="assets/house-prices-shap.png" alt="SHAP values of the seven most influential features in the house price model"></a>
<b><a href="HousePriceAdvanced/SupervizedLearning_HousePrice.ipynb">House price prediction</a></b><br>
Comparison of eight regression models on the Ames housing data. LightGBM performs best (R² 0.908). SHAP identifies overall quality and living area as the most influential features.
</td>
<td width="33%" valign="top">
<a href="IsolationForest/IsolationForest.ipynb"><img src="assets/fraud-anomaly-scores.png" alt="Distribution of Isolation Forest scores for normal and fraudulent transactions"></a>
<b><a href="IsolationForest/IsolationForest.ipynb">Credit card fraud detection</a></b><br>
284,807 transactions with a fraud rate of 0.17%. Isolation Forest places 58% of the frauds in the most anomalous 1%. Class-weighted XGBoost reaches a precision of 0.89 and a recall of 0.79.
</td>
<td width="33%" valign="top">
<a href="KMeansClustering/KMeansClustering.ipynb"><img src="assets/customer-segments.png" alt="Five customer segments by annual income and spending score"></a>
<b><a href="KMeansClustering/KMeansClustering.ipynb">Customer segmentation</a></b><br>
K-Means clustering on annual income and spending score. The elbow method and silhouette analysis both indicate five segments.
</td>
</tr>
</table>

## Projects

All scores are measured on held-out test data. When a project compares several models, the best score is shown.
Clustering projects are evaluated with the silhouette score.

### Regression

| Project | Approach | Dataset | Rows | R² |
|---|---|---|---:|---:|
| [House price prediction](HousePriceAdvanced/SupervizedLearning_HousePrice.ipynb) | Comparison of eight models, SHAP | House Prices | 1,460 | 0.908 |
| [Diamond price prediction](XGBoost/XGBoostRegression.ipynb) | XGBoost, randomized search | Diamonds | 53,940 | 0.980 |
| [Insurance cost prediction](InsuranceCost) | Linear models, polynomial features | Medical Cost | 1,338 | 0.836 |
| [California housing prices](DecisionTree/DecisionTree.ipynb) | Decision tree, grid search | California Housing | 20,640 | 0.724 |
| [Home energy consumption](KNN_Algorithm/KNN_Algorithm.ipynb) | KNN regression | Synthetic | 1,000 | 0.916 |
| [Advertising spend and sales](LinearRegression) | Linear regression | Synthetic | 100 | 0.916 |
| [Training hours and performance](PolyRegressionAndPipeline) | Polynomial regression pipeline | Synthetic | 100 | 0.979 |
| [Regularisation comparison](Ridge-Lasso-ElasticNet/Ridge-Lasso-ElasticNet.ipynb) | Ridge, Lasso, ElasticNet | Synthetic | 100 | 0.957 |

House prices are modelled on a logarithmic scale.

### Classification

| Project | Approach | Dataset | Rows | Result |
|---|---|---|---:|---|
| [Customer churn prediction](XGBoost/XGBoostClassifier.ipynb) | XGBoost, grid search | Telco Customer Churn | 7,043 | Accuracy 0.795, precision 0.69 |
| [SMS spam detection](NaiveBayesSmsSpamCollection) | Bag of words, Naive Bayes | SMS Spam Collection | 5,572 | Accuracy 0.976, precision 0.95 |
| [Breast cancer classification](Breast_cancer_withSVM/Breast_cancer_withSVM.ipynb) | SVM with RBF kernel | Breast Cancer Wisconsin | 569 | Accuracy 0.958 |
| [Credit risk classification](RandomForest/RandomForest.ipynb) | Random forest, randomized search | German Credit | 1,000 | Accuracy 0.760 |
| [Diabetes prediction](AdaboostClassifier/AdaboostClassifier.ipynb) | AdaBoost, KNN, random forest | Pima Indians Diabetes | 768 | Accuracy 0.745 |
| [Titanic survival prediction](LightGBM/LightGBM.py) | LightGBM, randomized search | Titanic | 891 | Accuracy 0.838 |
| [Loan approval](DecisionTree/DecisionTree.py) | Decision tree, grid search | Synthetic | 1,000 | ROC-AUC 0.881 |
| [Wine classification](KNN_Algorithm/KNN_Algorithm.ipynb) | KNN, grid search | Wine | 178 | Accuracy 1.000 |
| [Iris classification](Ir%C4%B1sMulticlass/Ir%C4%B1sMulticlass.ipynb) | Multinomial logistic regression | Iris | 150 | Accuracy 1.000 |
| [Churn with logistic regression](LogisticRegHyperparameterTunning/LogisticregressionandHyperparameterTunning.ipynb) | Logistic regression, grid search | Synthetic | 500 | Accuracy 1.000 |

The perfect scores come from small, easily separable test sets of 36, 30 and 100 samples.

### Clustering and anomaly detection

| Project | Approach | Dataset | Rows | Result |
|---|---|---|---:|---|
| [Customer segmentation](KMeansClustering/KMeansClustering.ipynb) | K-Means, elbow method | Mall Customers | 200 | Silhouette 0.554 |
| [Hierarchical customer segmentation](HierarcycalClustering/HierarchicalClustering.ipynb) | Agglomerative clustering, dendrogram | Mall Customers | 200 | Silhouette 0.558 |
| [Credit card fraud detection](IsolationForest/IsolationForest.ipynb) | Isolation Forest, XGBoost | Credit Card Fraud | 284,807 | Precision 0.89, recall 0.79 |

## Key findings

- **Feature scaling.** Standardising the inputs raises the accuracy of an RBF-kernel SVM from 0.881 to 0.958 on the
  breast cancer data.
- **Class imbalance.** Accuracy alone is misleading on skewed data. On German Credit the random forest reaches 0.760,
  while always predicting the majority class already gives 0.730.
- **Hyperparameter search.** The gain depends on the problem. Randomized search raises the accuracy of LightGBM on
  Titanic from 0.810 to 0.838, while grid search brings no improvement on house prices (R² 0.906 versus 0.908).
- **Text representation.** Word counts outperform TF-IDF in the Naive Bayes spam filter (accuracy 0.976 versus 0.942).
- **Regularisation.** On the synthetic data, Lasso sets the coefficients of all eight irrelevant features to zero.
- **Cluster quality.** Income and spending score alone give the clearest segments (silhouette 0.558). Adding age and
  gender lowers the score to 0.350.

## Tech stack

| Category | Tools |
|---|---|
| Language and environment | Python 3.11, Jupyter |
| Data processing | pandas, NumPy, SciPy |
| Visualisation | Matplotlib, Seaborn |
| Machine learning | scikit-learn, XGBoost, LightGBM |
| Model analysis | SHAP, kneed |

## Getting started

```bash
git clone https://github.com/eyyupkln/ML-Mini-Projects.git
cd ML-Mini-Projects
python -m venv .venv
.venv\Scripts\activate            # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

The Titanic and loan approval projects are standalone scripts:

```bash
python LightGBM/LightGBM.py
python DecisionTree/DecisionTree.py
```

## Datasets

| Dataset | Source | Availability |
|---|---|---|
| House Prices | [Kaggle](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) | Included |
| Medical Cost | [Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance) | Included |
| Telco Customer Churn | [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) | Included |
| Mall Customers | [Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) | Included |
| Credit Card Fraud | [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), ULB Machine Learning Group | Included |
| SMS Spam Collection | [UCI](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | Downloaded at run time |
| German Credit | [OpenML](https://www.openml.org/d/31) | Downloaded at run time |
| Pima Indians Diabetes | [OpenML](https://www.openml.org/d/37) | Downloaded at run time |
| California Housing | scikit-learn | Downloaded at run time |
| Breast Cancer, Wine, Iris | scikit-learn | Built-in |
| Diamonds, Titanic | seaborn | Downloaded at run time |

Synthetic datasets are generated with NumPy or scikit-learn.

## Contact

Eyyüp Kalan · [LinkedIn](https://www.linkedin.com/in/eyyupklnn)
