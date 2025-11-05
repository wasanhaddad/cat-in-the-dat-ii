# Cat-in-the-Dat II — Kaggle Competition

This repository contains a complete pipeline for:

- Exploratory Data Analysis (EDA)
- Feature engineering
- Model training using LightGBM / XGBoost
- Submission generation for Kaggle

---

## Project Structure

```
cat-in-the-dat-ii
├── data/                     # Raw data (NOT committed)
│   └── README.md
├── models/                   # Trained saved models
│   └── README.md
├── src/
│   ├── eda.py                # Exploratory data analysis
│   ├── feature_engineering.py # Preprocessing + encoding
│   └── modeling.py           # Training + CV + submission
├── requirements.txt
└── README.md
```

---

## How to Run

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Run model training & generate submission

This script will:

- Load data
- Apply preprocessing & encoding
- Train LightGBM & XGBoost
- Evaluate using validation AUC
- Select the best model
- Save trained models → models/
- Save submission CSV → data/submission.csv

---

## Best Model Result

- **Best Model:** XGBoost
- **Validation AUC:** 0.78544

---

## Notes

- The dataset is NOT included due to Kaggle license.
- Download the data manually and place inside:

```
data/
```

---

## Dependencies

All dependencies are listed in:

```
requirements.txt
```

---

## Kaggle Competition

https://www.kaggle.com/competitions/cat-in-the-dat-ii
