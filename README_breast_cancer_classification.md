# Breast Cancer Classification Assignment

## Objective

The objective of this assessment is to apply supervised learning classification techniques to a real-world dataset and compare the performance of different classification algorithms.

## Dataset

This project uses the **Breast Cancer dataset** available in the `sklearn` library through:

```python
from sklearn.datasets import load_breast_cancer
```

The dataset contains numerical measurements computed from breast cancer cell images. The target variable contains two classes: malignant and benign.

## Files Included

- `breast_cancer_classification.ipynb`: Main Jupyter Notebook with code, preprocessing, explanations, model training, evaluation, and comparison.
- `breast_cancer_classification_colab.py`: Separate Python code file that can be copied into Google Colab.
- `requirements.txt`: Required Python libraries.
- `README_breast_cancer_classification.md`: Project documentation.

## Preprocessing Steps

The dataset was converted into a pandas DataFrame for easier analysis. Missing values were checked using pandas. Although the dataset does not contain missing values, median imputation was included in the pipeline to make the workflow more reliable.

Feature scaling was performed using `StandardScaler`. This is necessary because the dataset contains numerical features with different ranges. Scaling is especially important for Logistic Regression, SVM, and k-NN because these models are affected by feature magnitude.

The data was split into training and testing sets using an 80:20 ratio. Stratification was used so both classes were represented proportionally in the training and testing data.

## Classification Models Implemented

The following algorithms were implemented:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Machine (SVM)
- k-Nearest Neighbors (k-NN)

## Model Evaluation

The models were compared using:

- Accuracy
- Precision
- Recall
- F1 Score

## Result Summary

In the verified run, **Logistic Regression** and **Support Vector Machine (SVM)** achieved the best performance. Logistic Regression was selected as the best overall model because it performed very well while remaining simple and interpretable.

The **Decision Tree Classifier** performed the worst because a single decision tree can overfit the training data and may not generalize as well as the other models.

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Open the notebook:

```bash
jupyter notebook breast_cancer_classification.ipynb
```

You can also upload `breast_cancer_classification.ipynb` directly to Google Colab and run all cells.
