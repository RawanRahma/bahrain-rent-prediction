# Bahrain Rental Price Prediction

Predicting the monthly rent (in BHD) of homes in Bahrain from their listing details. This is my Project 3 for the data science course, run as a Kaggle competition.

**Best result: a Kaggle MAE of 101.10 BHD**, down from 199.00 with my first submission.

- **Problem type:** regression (predicting a number)
- **Target:** `rent`, the monthly rent in BHD
- **Metric:** Mean Absolute Error (MAE), which is how many BHD the predictions are off by on average. Lower is better.
- **Best model:** the average of Random Forest, XGBoost and CatBoost, trained on log(rent)

## Contents
1. [Results](#results)
2. [The data](#the-data)
3. [My approach](#my-approach)
4. [What I learned](#what-i-learned)
5. [Repository structure](#repository-structure)
6. [How to run it](#how-to-run-it)
7. [Limitations and next steps](#limitations-and-next-steps)

## Results

### Kaggle submissions
| # | Model | Validation MAE | Kaggle MAE |
|---|---|---|---|
| 1 | Median rent of each property type | not measured | 199.00 |
| 2 | KNN (k = 7, distance weights) | 128.6 | 123.82 |
| 3 | KNN (k = 7, distance weights) on log(rent) | 127.0 | 123.71 |
| 4 | **Average of Random Forest, XGBoost and CatBoost** | **105.0** | **101.10** |

The details of every experiment, including the ones I did not submit, are in [experiments.md](experiments.md).

## The data
| File | Rows | Columns | Notes |
|---|---|---|---|
| `train.csv` | 27,763 | 37 | includes `rent` |
| `test.csv` | 6,941 | 36 | no `rent`, this is what I predict |

Each row is one rental listing, with details such as property type, governorate, city, area, size, bedrooms, bathrooms and furnishing. About half of the listings are missing details such as furnishing, description and coordinates.

The data is not included in this repository. It can be downloaded from the Kaggle competition page.

## My approach

### 1. Cleaning ([01_cleaning.ipynb](01_cleaning.ipynb))
Every step was applied to both train and test, and every value used to fill a gap was calculated from train only.

- **Dropped columns** that were empty, almost empty or had only one value, and text and ID columns such as the URL and description.
- **Fixed unrealistic areas:** areas of 10 sqm or less (207 train rows, 66 test rows) were treated as missing. I filled them with the median area of the same property type and number of bedrooms.
- **Filled missing bedrooms and bathrooms** with the median of the same property type.
- **Kept "unknown" as its own category** for columns like `furnished`, instead of guessing.
- **Added flag columns**, such as `has_extra_info`, `area_missing` and `has_plot_size`, so the models know which details were really there.
- **Kept the very expensive listings** and tested their effect during modeling.

### 2. Exploratory data analysis ([02_EDA.ipynb](02_EDA.ipynb))
- **Rent is right-skewed.** The median is 450 BHD and the mean is 584, but the highest rent is 25,000.
- **Property type matters a lot.** The median rent is about 2,700 BHD for whole buildings, 950 for villas and 400 for apartments.
- **Bigger homes cost more.** Correlation with rent is 0.64 for area, 0.61 for bathrooms and 0.54 for bedrooms.
- **Location makes a big difference.** The median in Hamala is about 1,200 BHD, around 4 times the median in Riffa (about 280).
- **Listing year has little effect.** The median stays between 450 and 500 BHD from 2023 to 2026.

### 3. Modeling ([03_modeling.ipynb](03_modeling.ipynb))
I split the training data into 80% for training and 20% for validation, and used the same split for every model so the scores can be compared.

| Model | Validation MAE | With area and coordinates |
|---|---|---|
| Baseline (median rent for everyone) | 263.0 | - |
| Linear Regression | 139.3 | - |
| Lasso | 139.2 | - |
| Ridge | 138.9 | - |
| KNN on log(rent) | 127.0 | - |
| Decision Tree | 126.6 | 123.9 |
| Bagging | 115.3 | 111.2 |
| Random Forest | 114.4 | 109.5 |
| XGBoost | 111.5 | 105.8 |
| CatBoost | 111.3 | 106.4 |
| **Average of Random Forest, XGBoost and CatBoost** | - | **105.0** |

**Main decisions**
- **Training on log(rent):** rent is very skewed, so I trained on `log1p(rent)` and turned the predictions back into BHD with `expm1`. This helped KNN, and I used it for all the tree-based models.
- **Adding detailed location:** I first used only `city` and `governorate`. Adding `area`, `latitude` and `longitude` improved every tree-based model.
- **Averaging three models:** each model makes different mistakes, so averaging can cancel some of them out. It scored 105.0 on validation, against 105.8 for XGBoost alone.

## What I learned
- The linear models all stopped at about 139 BHD. A straight line could not capture how differently rent behaves across places and property types.
- One decision tree was only slightly better than KNN, but combining many trees made a big difference.
- Better location features lowered the error by about 3 to 6 BHD, depending on the model.
- Averaging good models helped, but the gain was small (less than 1 BHD).

## Repository structure
| File | What it contains |
|---|---|
| `01_cleaning.ipynb` | Inspecting and cleaning the data |
| `02_EDA.ipynb` | Charts and insights about what affects rent |
| `03_modeling.ipynb` | All the models, their scores and the Kaggle submissions |
| `experiments.md` | A log of every experiment and submission |
| `submissions/` | The files uploaded to Kaggle |

## How to run it
1. Install the libraries: `pip install pandas numpy matplotlib scikit-learn xgboost catboost jupyter`
2. Download `train.csv`, `test.csv` and `sample_submission.csv` from the Kaggle competition page.
3. Make one project folder with three folders inside it, because the notebooks read from `../data/` and save to `../submissions/`:
   - `data/` for the three Kaggle files
   - `submissions/` (can start empty)
   - `notebooks/` for the three notebooks
4. Run the notebooks in order: `01_cleaning`, `02_EDA`, then `03_modeling`.

## Limitations and next steps
- The tree-based models overfit to some extent: their training error is much lower than their validation error.
- I compared the models on a single 80/20 split. Cross-validation would give a more reliable comparison.
- The model settings have not been tuned yet. `GridSearchCV` is the next thing to try.
- `amenities` and the listing descriptions are not used yet, and could become new features.

## Progress
- [x] Cleaning
- [x] EDA
- [x] Modeling
- [x] Kaggle submissions

---
Made by Rawan Rahma, DSB-4
