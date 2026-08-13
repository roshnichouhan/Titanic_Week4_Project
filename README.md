# Titanic Survival Analysis and Prediction

## 📌 Project Overview

This project analyzes the Titanic passenger dataset to identify the major factors that influenced passenger survival and builds a Machine Learning model to predict whether a passenger survived.

The project combines **Exploratory Data Analysis (EDA), Data Visualization, Data Preprocessing, and Machine Learning** using Python.

---

## 🎯 Objectives

* Analyze the Titanic passenger dataset.
* Understand the distribution of survivors and non-survivors.
* Study the relationship between survival and gender.
* Analyze survival based on passenger class.
* Investigate the effect of age and fare on survival.
* Handle missing values.
* Encode categorical variables.
* Build a Logistic Regression classification model.
* Evaluate the model using accuracy, precision, recall, F1-score, and confusion matrix.

---

## 📊 Dataset

The project uses the Titanic passenger dataset.

### Dataset Information

* **Rows:** 891
* **Columns:** 12
* **Target Variable:** `Survived`

### Important Features

| Feature     | Description                       |
| ----------- | --------------------------------- |
| PassengerId | Unique passenger ID               |
| Survived    | Survival status (0 = No, 1 = Yes) |
| Pclass      | Passenger class                   |
| Name        | Passenger name                    |
| Sex         | Passenger gender                  |
| Age         | Passenger age                     |
| SibSp       | Number of siblings/spouses aboard |
| Parch       | Number of parents/children aboard |
| Ticket      | Ticket number                     |
| Fare        | Passenger fare                    |
| Cabin       | Cabin number                      |
| Embarked    | Port of embarkation               |

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn

---

## 🔍 Exploratory Data Analysis

The following analyses were performed:

### 1. Survival Distribution

Analyzed the number and percentage of passengers who survived and did not survive.

### 2. Survival by Gender

Compared survival rates between male and female passengers.

### 3. Survival by Passenger Class

Analyzed survival rates for first, second, and third-class passengers.

### 4. Age Analysis

Studied the age distribution of passengers and its relationship with survival.

### 5. Fare Analysis

Compared passenger fares between survivors and non-survivors.

### 6. Correlation Analysis

Used a correlation heatmap to understand relationships between numerical variables.

---

## 📈 Data Visualization

The project generates the following visualizations:

* Titanic Survival Count
* Survival by Gender
* Survival by Passenger Class
* Age Distribution by Survival
* Fare Distribution by Survival
* Correlation Heatmap
* Confusion Matrix

---

## 🤖 Machine Learning

### Model Used

**Logistic Regression**

Logistic Regression was selected because the target variable is binary:

```text
0 → Did Not Survive
1 → Survived
```

### Features Used

```text
Pclass
Sex
Age
SibSp
Parch
Fare
Embarked
```

---

## 🔄 Machine Learning Workflow

```text
Titanic Dataset
      ↓
Data Cleaning
      ↓
Exploratory Data Analysis
      ↓
Feature Selection
      ↓
Train/Test Split
      ↓
Missing Value Handling
      ↓
Categorical Encoding
      ↓
Logistic Regression
      ↓
Prediction
      ↓
Model Evaluation
```

---

## 📏 Model Evaluation

The model is evaluated using:

### Accuracy

Measures the percentage of correctly classified passengers.

### Precision

Measures how many passengers predicted as survivors actually survived.

### Recall

Measures how many actual survivors were correctly identified.

### F1-Score

Provides a balance between precision and recall.

### Confusion Matrix

Shows:

* True Positives
* True Negatives
* False Positives
* False Negatives

---

## 📁 Project Structure

```text
Week4-Titanic-Project/
│
├── titanic.csv
├── main.py
├── README.md
├── Titanic_Report.pdf
│
├── survival_count.png
├── survival_by_gender.png
├── survival_by_class.png
├── age_distribution.png
├── fare_survival.png
├── correlation_heatmap.png
└── confusion_matrix.png
```

---

## ▶️ How to Run the Project

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

### Step 2: Open the project

```bash
cd Week4-Titanic-Project
```

### Step 3: Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Step 4: Run the project

```bash
python main.py
```

---

## 📌 Key Findings

The analysis shows that passenger characteristics such as **gender and passenger class** were important factors associated with survival.

Female passengers generally had a higher survival rate than male passengers, while passengers in higher classes generally had better survival outcomes.

Age and fare also showed meaningful differences between survivors and non-survivors.

---

## ✅ Conclusion

This project demonstrates an end-to-end Data Analysis and Machine Learning workflow using the Titanic dataset.

The project helped develop practical skills in:

* Data loading
* Data cleaning
* Exploratory Data Analysis
* Data visualization
* Feature selection
* Categorical encoding
* Logistic Regression
* Classification evaluation

---

## 👩‍💻 Author

**Roshni Chouhan**

Data Science / Machine Learning Project

---

## 📄 Project Report

A detailed 5-minute project report is included in:

```text
Titanic_Report.pdf
```
