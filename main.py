# ============================================================
# WEEK 4 - TITANIC SURVIVAL ANALYSIS
# DATA ANALYSIS + VISUALIZATION + MACHINE LEARNING
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# 1. LOAD DATASET
# ============================================================

df = pd.read_csv("titanic.csv")

print("\n================ DATASET =================")
print("Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())


# ============================================================
# 2. BASIC INFORMATION
# ============================================================

print("\n================ DATA TYPES =================")
print(df.dtypes)

print("\n================ MISSING VALUES =================")
print(df.isnull().sum())

print("\nTotal missing values:")
print(df.isnull().sum().sum())

print("\n================ STATISTICAL SUMMARY =================")
print(df.describe())


# ============================================================
# 3. SURVIVAL ANALYSIS
# ============================================================

print("\n================ SURVIVAL COUNT =================")

print(df["Survived"].value_counts())

print("\nSurvival percentage:")

survival_percentage = (
    df["Survived"]
    .value_counts(normalize=True)
    .mul(100)
)

print(survival_percentage)


# ============================================================
# 4. SURVIVAL BY GENDER
# ============================================================

print("\n================ SURVIVAL BY GENDER =================")

gender_survival = pd.crosstab(
    df["Sex"],
    df["Survived"],
    normalize="index"
) * 100

print(gender_survival)


# ============================================================
# 5. SURVIVAL BY PASSENGER CLASS
# ============================================================

print("\n================ SURVIVAL BY CLASS =================")

class_survival = pd.crosstab(
    df["Pclass"],
    df["Survived"],
    normalize="index"
) * 100

print(class_survival)


# ============================================================
# 6. SURVIVAL BY AGE
# ============================================================

print("\n================ AGE ANALYSIS =================")

print(
    df.groupby("Survived")["Age"].mean()
)


# ============================================================
# 7. SURVIVAL BY EMBARKED PORT
# ============================================================

print("\n================ SURVIVAL BY PORT =================")

port_survival = pd.crosstab(
    df["Embarked"],
    df["Survived"],
    normalize="index"
) * 100

print(port_survival)


# ============================================================
# 8. DATA VISUALIZATION
# ============================================================

sns.set_theme(style="whitegrid")


# Survival count

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Survived"
)

plt.title("Titanic Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")

plt.tight_layout()
plt.savefig("survival_count.png")
plt.show()


# Survival by gender

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Sex",
    hue="Survived"
)

plt.title("Survival by Gender")
plt.xlabel("Gender")
plt.ylabel("Number of Passengers")

plt.tight_layout()
plt.savefig("survival_by_gender.png")
plt.show()


# Survival by passenger class

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Pclass",
    hue="Survived"
)

plt.title("Survival by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Number of Passengers")

plt.tight_layout()
plt.savefig("survival_by_class.png")
plt.show()


# Age distribution

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Age",
    hue="Survived",
    kde=True,
    bins=30
)

plt.title("Age Distribution by Survival")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")

plt.tight_layout()
plt.savefig("age_distribution.png")
plt.show()


# Fare vs survival

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Survived",
    y="Fare"
)

plt.title("Fare Distribution by Survival")
plt.xlabel("Survived")
plt.ylabel("Fare")

plt.tight_layout()
plt.savefig("fare_survival.png")
plt.show()


# Correlation heatmap

plt.figure(figsize=(9, 7))

numeric_df = df.select_dtypes(include=np.number)

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Titanic Correlation Heatmap")

plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()


# ============================================================
# 9. MACHINE LEARNING
# ============================================================

print("\n================ MACHINE LEARNING =================")


# Target
target = "Survived"

# Features selected for prediction
features = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked"
]

X = df[features]
y = df[target]


# ============================================================
# 10. TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data :", X_test.shape)


# ============================================================
# 11. NUMERICAL + CATEGORICAL FEATURES
# ============================================================

numeric_features = [
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "Fare"
]

categorical_features = [
    "Sex",
    "Embarked"
]


# ============================================================
# 12. PREPROCESSING
# ============================================================

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]
)


categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ]
)


# ============================================================
# 13. LOGISTIC REGRESSION
# ============================================================

model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000
            )
        )
    ]
)


# ============================================================
# 14. TRAIN MODEL
# ============================================================

print("\nTraining Logistic Regression...")

model.fit(
    X_train,
    y_train
)

print("Training completed!")


# ============================================================
# 15. PREDICTION
# ============================================================

y_pred = model.predict(X_test)


print("\n================ PREDICTIONS =================")

print("Actual:")
print(y_test.values[:20])

print("\nPredicted:")
print(y_pred[:20])


# ============================================================
# 16. MODEL EVALUATION
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n================ MODEL PERFORMANCE =================")

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred
    )
)


# ============================================================
# 17. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\nConfusion Matrix:")
print(cm)


plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Survived", "Survived"],
    yticklabels=["Not Survived", "Survived"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()


# ============================================================
# 18. FINAL RESULT
# ============================================================

print("\n================================================")
print("       TITANIC SURVIVAL PREDICTION")
print("================================================")

print(
    f"Logistic Regression Accuracy: "
    f"{accuracy * 100:.2f}%"
)

print("\nProject completed successfully!")