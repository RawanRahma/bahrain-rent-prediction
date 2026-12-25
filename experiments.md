# Experiments log

This file records every model I try and every Kaggle submission I make: what went into it, how it scored, and what I decided next.

- **Goal:** predict monthly rent (BHD) for the 6,941 listings in the test set
- **Metric:** Mean Absolute Error (MAE), lower is better. An MAE of 100 means the predictions are off by 100 BHD on average.

## Progress

| Stage | Status | Notebook | First added |
|---|---|---|---|
| Cleaning | Done | `01_cleaning.ipynb` | 15 Dec 2026, updated 25 Dec |
| EDA | Done | `02_EDA.ipynb` | 19 Dec 2026, updated 25 Dec |
| Modeling | Done: baseline, linear models, KNN and tree-based models | `03_modeling.ipynb` | 23 Dec 2026, updated 25 Dec |

## Submissions

One row per file uploaded to Kaggle, oldest first. The details are in the matching experiment entry below.

| # | Date | File | Model | What changed from the last one | Validation MAE | Kaggle MAE |
|---|---|---|---|---|---|---|
| 1 | 10 Dec 2026 | `sub_01_median_by_type.csv` | Median rent of each property type | First submission, no model yet | not measured | 199.00 |
| 2 | 19 Dec 2026 | `sub_02_knn.csv` | KNN (k = 7, distance weights) | First machine learning model submitted, using all 103 columns | 128.6 | 123.82 |
| 3 | 19 Dec 2026 | `sub_03_knn_log.csv` | KNN (k = 7, distance weights) on log(rent) | Trained on log(rent) instead of rent | 127.0 | 123.71 |
| 4 | 25 Dec 2026 | `sub_04_tree_average.csv` | Average of Random Forest, XGBoost and CatBoost on log(rent) | Tree-based models, plus `area` and coordinates as new features | 105.0 | **101.10** |

**Best so far:** submission 4, with a Kaggle MAE of **101.10**. That is about 98 BHD better than my first submission, and about 23 BHD better than KNN.

Validation MAE comes from my own 80/20 split of the training data. Kaggle MAE comes from the test set, so the two numbers are not expected to match exactly.

## What every experiment starts from

### Cleaned data (from `01_cleaning.ipynb`)
- Dropped columns that were empty, almost empty, or had only one value, plus text and ID columns.
- Areas of 10 sqm or less were treated as missing (207 train rows, 66 test rows) and filled with the median area for the same property type and number of bedrooms.
- Missing bedrooms and bathrooms were filled with medians.
- Missing categories such as `furnished` were filled with "unknown".
- Flag columns were added: `has_extra_info`, `area_missing`, `has_plot_size`, `has_listing_date`, `has_availability_date`.
- All fill values were calculated from train only.

### Findings that guide the models (from `02_EDA.ipynb`)
- Rent is right-skewed: the median is 450 BHD, the mean is 584 and the maximum is 25,000.
- Property type is one of the most important features: the median is about 2,700 BHD for whole buildings, 950 for villas and 400 for apartments.
- Correlation with rent: `area_sqm` 0.64, `bathrooms` 0.61, `bedrooms` 0.54.
- Location matters: the median in Hamala is about 1,200 BHD, against about 280 in Riffa.
- Listing year has little effect on rent.

### Setup shared by the models (from `03_modeling.ipynb`)
- Dropped `listing_date`, `availability_date`, `area`, `location_full`, `latitude` and `longitude`, which left 19 features. Experiments 10 and 11 add `area`, `latitude` and `longitude` back.
- Turned the text columns into 0/1 columns with `get_dummies`, giving 103 columns (243 in experiments 10 and 11), and gave test the same columns.
- Split train into 80% training (22,210 rows) and 20% validation (5,553 rows), with `random_state=42`.
- Before making a submission file, trained the chosen model again on all of the training data.

## Experiments

### All results, best first

| Experiment | Model | Validation MAE | Submitted |
|---|---|---|---|
| 11 | **Average of Random Forest, XGBoost and CatBoost** | **105.0** | Yes, submission 4 |
| 10 | XGBoost, with area and coordinates | 105.8 | No |
| 10 | CatBoost, with area and coordinates | 106.4 | No |
| 10 | Random Forest, with area and coordinates | 109.5 | No |
| 10 | Bagging, with area and coordinates | 111.2 | No |
| 9 | CatBoost | 111.3 | No |
| 9 | XGBoost | 111.5 | No |
| 9 | Random Forest | 114.4 | No |
| 9 | Bagging | 115.3 | No |
| 10 | Decision Tree, with area and coordinates | 123.9 | No |
| 9 | Decision Tree | 126.6 | No |
| 7 | KNN (k = 7, distance, log rent) | 127.0 | Yes, submission 3 |
| 8 | KNN (k = 7, distance, log rent, no rents above 10,000) | 127.5 | No |
| 6 | KNN (k = 7, distance, no rents above 10,000) | 127.7 | No |
| 5 | KNN (k = 7, distance) | 128.6 | Yes, submission 2 |
| 5 | KNN (k = 7, equal weights) | 129.9 | No |
| 4 | Ridge | 138.9 | No |
| 4 | Lasso | 139.2 | No |
| 2 | Linear Regression | 139.3 | No |
| 3 | Linear Regression (log rent) | 142.6 | No |
| 1 | Median rent for every listing | 263.0 | No |

### Experiment 1: Baselines
- **Idea:** get a simple score to beat before building a model.
- **What I did:** predicted the overall median rent for every listing (validation MAE 263.0). For submission 1, I used the median rent of each property type (Kaggle MAE 199.00).
- **What I learned:** property type alone already makes the predictions much better than one number for everyone.

### Experiment 2: Linear Regression
- **Idea:** start with the simplest real model, using all 103 columns.
- **Train MAE:** 139.1. **Validation MAE:** 139.3
- **What I learned:** the two scores are almost equal, so the model is not overfitting. It predicts too low for expensive listings, and gives some cheap listings a rent near 0.

### Experiment 3: Linear Regression on log(rent)
- **Idea:** rent is right-skewed, so training on `log1p(rent)` might help.
- **Train MAE:** 136.4. **Validation MAE:** 142.6
- **What I learned:** the plot looked better, with no predictions near 0, but the MAE was slightly worse. I did not use it.

### Experiment 4: Ridge and Lasso
- **Idea:** keep the coefficients small, because many columns are 0/1 and some features are correlated.
- **Settings:** `StandardScaler` in a pipeline, 50 alphas from 0.001 to 1000, 5-fold cross-validation. Best alpha: about 429 for Ridge and 0.16 for Lasso.
- **Validation MAE:** Ridge 138.9, Lasso 139.2
- **What I learned:** regularization made almost no difference, because the model was not overfitting. The linear models stop at about 139.

### Experiment 5: KNN (submission 2)
- **Idea:** predict from similar listings instead of one straight line.
- **Settings:** `StandardScaler` in a pipeline. I tried k = 3, 5, 7, 10, 15, 20 and 30, then `weights="distance"` for k = 5, 7, 10 and 15.
- **Validation MAE:** 129.9 with k = 7 and equal weights, 128.6 with k = 7 and distance weights
- **Kaggle MAE:** 123.82
- **What I learned:** KNN beat the linear models by about 10 BHD. A small k was noisy, and a large k averaged listings that were not really similar.

### Experiment 6: KNN without the extreme rents
- **Idea:** answer the question from the cleaning notebook about whether extreme rents hurt the model. Rows were removed from the training part only.
- **Validation MAE:** 127.7 without rents above 10,000 (5 rows removed), 128.3 above 5,000 (14 rows), 129.0 above 3,000 (32 rows)
- **What I learned:** removing the 5 highest rents helped a little. Removing more helped less or made it worse, because those listings are expensive but real.

### Experiment 7: KNN on log(rent) (submission 3)
- **Idea:** log did not help Linear Regression, but it might help KNN.
- **Validation MAE:** 127.0
- **Kaggle MAE:** 123.71
- **What I learned:** this was my best model at that point. A few very expensive neighbours no longer pull the average up. The gain on Kaggle was small (0.11 BHD).

### Experiment 8: KNN on log(rent), without rents above 10,000
- **Idea:** combine the two changes that helped.
- **Validation MAE:** 127.5
- **What I learned:** slightly worse than log alone, so no rows need to be removed.

### Experiment 9: Tree-based models
- **Idea:** trees can learn patterns that a straight line can't, and combining many trees should be better than using one.
- **Settings:** same 103 columns, trained on log(rent).
  - Decision Tree: `max_depth=20`, `min_samples_leaf=5`
  - Bagging: 100 trees
  - Random Forest: 300 trees, `max_features=0.3`
  - XGBoost: 1,000 trees, `learning_rate=0.05`, `max_depth=8`
  - CatBoost: 2,000 trees, `learning_rate=0.1`, `depth=8`

| Model | Train MAE | Validation MAE |
|---|---|---|
| Decision Tree | 104.0 | 126.6 |
| Bagging | 56.7 | 115.3 |
| Random Forest | 56.5 | 114.4 |
| XGBoost | 67.9 | 111.5 |
| CatBoost | 80.3 | 111.3 |

- **What I learned:** a single tree was only slightly better than KNN, but combining many trees helped a lot. Train MAE is much lower than validation, so there is some overfitting.

### Experiment 10: Adding area and coordinates
- **Idea:** location matters a lot for rent, and `city` alone may miss some detail.
- **Settings:** same models as experiment 9, with `area`, `latitude` and `longitude` added. Areas written two ways, such as "Adliya" and "Adliya, Manama", were joined. Missing coordinates were filled with 0.

| Model | Train MAE | Validation MAE |
|---|---|---|
| Decision Tree | 100.7 | 123.9 |
| Bagging | 52.5 | 111.2 |
| Random Forest | 51.8 | 109.5 |
| XGBoost | 67.5 | 105.8 |
| CatBoost | 76.2 | 106.4 |

- **What I learned:** all five models improved. XGBoost became the best single model.

### Experiment 11: Averaging the best three models (submission 4)
- **Date:** 25 Dec 2026
- **Idea:** each model makes different mistakes, so averaging their predictions can cancel some of them out.
- **Settings:** the average of the Random Forest, XGBoost and CatBoost models from experiment 10. For the submission, all three were trained again on all the training data.
- **Validation MAE:** 105.0
- **Kaggle MAE:** 101.10
- **What I learned:** this is my best result. The average was slightly better than XGBoost alone (105.8).

## What I want to try next
- [x] Tree-based models: decision tree, bagging, random forest, XGBoost and CatBoost
- [x] `area` (204 values) and the coordinates
- [ ] Tune the tree-based models with `GridSearchCV`
- [ ] New features, for example from `amenities` or the listing descriptions
