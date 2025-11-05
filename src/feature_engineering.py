# FEATURE ENGINEERING

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split 
from category_encoders import TargetEncoder
from sklearn.preprocessing import OneHotEncoder


# Load data
train = pd.read_csv("../data/train.csv")
test = pd.read_csv("../data/test.csv")

# Drop ID
train = train.drop("id", axis=1)
test = test.drop("id", axis=1)

# Identify columns
cat_cols = train.select_dtypes(include="object").columns.tolist()
num_cols = train.select_dtypes(include=["float64", "int64"]).columns.tolist()

# Remove target from numeric list
num_cols = [c for c in num_cols if c != "target"]

print("Categorical columns:", len(cat_cols))
print("Numeric columns:", len(num_cols))

#  Train / Validation Split

X = train.drop("target", axis=1)
y = train["target"]

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print("Train size:", X_train.shape)
print("Validation size:", X_val.shape)


# Handle Missing Values

# Fill categorical
X_train[cat_cols] = X_train[cat_cols].fillna("Missing")
X_val[cat_cols]   = X_val[cat_cols].fillna("Missing")
test[cat_cols]    = test[cat_cols].fillna("Missing")

# Fill numeric using TRAIN median
for col in num_cols:
    median_value = X_train[col].median()
    X_train[col] = X_train[col].fillna(median_value)
    X_val[col]   = X_val[col].fillna(median_value)
    test[col]    = test[col].fillna(median_value)


# Encoding
# Low-cardinality → One-Hot
low_cat = [c for c in cat_cols if train[c].nunique() < 15]

# High-cardinality → Target Encoding
high_cat = [c for c in cat_cols if train[c].nunique() >= 15]

print("Low-cardinality:", len(low_cat))
print("High-cardinality:", len(high_cat))


# Target Encoding
te = TargetEncoder(cols=high_cat)

X_train[high_cat] = te.fit_transform(X_train[high_cat], y_train)
X_val[high_cat]   = te.transform(X_val[high_cat])
test[high_cat]    = te.transform(test[high_cat])


# One-Hot Encoding → (only low)
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

# Fit only on TRAIN
ohe.fit(X_train[low_cat])

# Transform
train_ohe = ohe.transform(X_train[low_cat])
val_ohe   = ohe.transform(X_val[low_cat])
test_ohe  = ohe.transform(test[low_cat])

# Convert to DF
ohe_cols = ohe.get_feature_names_out(low_cat)
train_ohe = pd.DataFrame(train_ohe, columns=ohe_cols, index=X_train.index)
val_ohe   = pd.DataFrame(val_ohe,   columns=ohe_cols, index=X_val.index)
test_ohe  = pd.DataFrame(test_ohe,  columns=ohe_cols, index=test.index)

# Drop old one-hot columns
X_train = X_train.drop(columns=low_cat)
X_val   = X_val.drop(columns=low_cat)
test    = test.drop(columns=low_cat)

# Concatenate OHE back
X_train = pd.concat([X_train, train_ohe], axis=1)
X_val   = pd.concat([X_val,   val_ohe],   axis=1)
test    = pd.concat([test,    test_ohe],  axis=1)

print("After encoding shapes:")
print("Train:", X_train.shape)
print("Val:", X_val.shape)
print("Test:", test.shape)

# Cyclic features
def add_cyclic(df, col, max_val):
    df[col + "_sin"] = np.sin(2 * np.pi * df[col] / max_val)
    df[col + "_cos"] = np.cos(2 * np.pi * df[col] / max_val)
    return df

if "day" in X_train.columns:
    X_train = add_cyclic(X_train, "day", 7)
    X_val   = add_cyclic(X_val,   "day", 7)
    test    = add_cyclic(test,    "day", 7)

if "month" in X_train.columns:
    X_train = add_cyclic(X_train, "month", 12)
    X_val   = add_cyclic(X_val,   "month", 12)
    test    = add_cyclic(test,    "month", 12)
