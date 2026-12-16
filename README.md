# Task 4: Classification with Logistic Regression

## Project Overview
This project demonstrates binary classification using Logistic Regression on the Breast Cancer Wisconsin dataset. The model predicts whether a tumour is Benign or Malignant based on various features.

## Objective
1. Select a binary classification dataset.
2. Split the dataset into training and testing sets.
3. Standardize the features.
4. Train a Logistic Regression model.
5. Evaluate the model using a Confusion Matrix, Precision, Recall, and ROC-AUC.
6. Tune the classification threshold.
7. Understand and visualize the Sigmoid function.

## Dataset
**Dataset:** Breast Cancer Wisconsin Dataset

**Source:** Scikit-learn (`sklearn.datasets.load_breast_cancer`)

- Total records: 569
- Features: 30
- Target variable: Diagnosis

### Target Encoding

| Diagnosis | Encoded Value |
|---|---:|
| Benign | 1 |
| Malignant | 0 |

The unnecessary `id` and `Unnamed: 32` columns were removed during data cleaning.

## Tools and Technologies
- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Project Workflow

### 1. Data Loading
Loaded the Breast Cancer Wisconsin dataset and converted it into a Pandas DataFrame.

### 2. Data Cleaning
- Checked missing values.
- Removed unnecessary columns (`id` and `Unnamed: 32`).
- Encoded the diagnosis column into numerical values.
- Checked the dataset for missing and infinite values.

### 3. Separate Features and Target
- X: Independent features.
- y: Target variable (diagnosis).

### 4. Train-Test Split
Split the dataset into:
- 80% Training data.
- 20% Testing data.

Used `train_test_split()` with `random_state=42` and `stratify=y`.

### 5. Feature Standardization
Used `StandardScaler()` to standardize the input features.

- Applied `fit_transform()` to training data.
- Applied `transform()` to testing data.

### 6. Model Training
Trained a Logistic Regression model using Scikit-learn.

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)
```

### 7. Model Prediction
Used the trained model to predict the diagnosis of the testing dataset.

### 8. Model Evaluation

Evaluated the model using the following metrics:

**Accuracy:** Measures the percentage of correctly classified samples.

**Confusion Matrix:** Shows correct and incorrect classifications.

**Precision:** Measures how many predicted positive samples are actually positive.

**Recall:** Measures how many actual positive samples are correctly identified.

**ROC-AUC:** Measures the model's ability to distinguish between the two classes.

### 9. Threshold Tuning
Experimented with different classification thresholds, including 0.5 and 0.4, to understand how changing the threshold affects predictions, precision, and recall.

### 10. Sigmoid Function
Visualized the Sigmoid function used in Logistic Regression.

Mathematical formula:

σ(z) = 1 / (1 + e⁻ᶻ)

The sigmoid function converts input values into probabilities between 0 and 1.

## Model Performance

The Logistic Regression model achieved the following results on the test dataset:

| Evaluation Metric | Result |
|---|---:|
| Accuracy | Approximately 98% |
| Precision | 0.9861 |
| Recall | 0.9861 |
| ROC-AUC | Evaluated and plotted |

*Precision and Recall above refer to the Benign class (class 1).*

## Visualizations
The project includes:

1. Confusion Matrix Heatmap.
2. ROC Curve.
3. Sigmoid Function Graph.
4. Threshold comparison.

## Key Learnings
- Understanding binary classification.
- Data preprocessing and feature standardization.
- Training a Logistic Regression model.
- Evaluating classification performance.
- Understanding Precision, Recall, and ROC-AUC.
- Tuning classification thresholds.
- Understanding the Sigmoid function.

## Conclusion
Successfully implemented a Logistic Regression classification model using the Breast Cancer Wisconsin dataset. The model achieved approximately 98% accuracy on the test dataset. This project provided practical experience in binary classification, model evaluation, threshold tuning, and probability-based predictions.

**Note:** This project is for educational purposes only and is not intended for clinical diagnosis.
