# CreditWise – Loan Approval Prediction

A supervised machine learning project that predicts whether a loan application will be **approved or rejected**, built for a bank use case (SecureTrust Bank) using Python and scikit-learn.

## Problem Statement

Banks receive many loan applications and need a fast, consistent way to screen them. This project builds a **binary classification** model that predicts loan approval from applicant details such as employment status, loan purpose and property area.

## Dataset

- **File:** `loan_approval_data.csv`
- **Size:** 1,000 records and 19 columns
- **Target:** loan approved or not (binary)

## Approach

1. **Data cleaning:** filled missing numeric values with the mean and missing categorical values with the mode
2. **EDA:** explored distributions and relationships in the data
3. **Feature engineering:** one-hot encoded `Employment_Status`, `Loan_Purpose`, `Property_Area` and `Employer_Category`; label-encoded binary columns
4. **Model training:** trained and compared Logistic Regression, k-Nearest Neighbours (KNN) and Naive Bayes
5. **Evaluation:** compared models using Precision, Recall and F1 score
6. **Threshold tuning:** adjusted the decision threshold to prioritise precision

## Results

**Best model: Logistic Regression** (evaluated on a held-out test set of 190 applications)

| Metric | Default threshold (0.5) | Tuned threshold (0.65) |
|---|---|---|
| Precision | 0.86 | **0.91** |
| Recall | 0.80 | 0.70 |
| F1 score | **0.83** | 0.80 |
| Accuracy | **0.89** | 0.88 |

**Why threshold 0.65?** For loan approval, wrongly approving a risky applicant is costly, so precision was prioritised over recall. The threshold was chosen using 5-fold cross-validation on the training data, which showed precision rising as the threshold increased. On the test set, moving from 0.5 to 0.65 raised precision from 0.86 to 0.91, at the cost of lower recall (0.80 to 0.70).

## Visualisations

**Model comparison**

![Model comparison](model_comparison.png)

**Confusion matrices**

![Confusion matrices](confusion_matrices.png)

**ROC curve**

![ROC curve](roc_curve.png)

**Threshold tuning**

![Threshold tuning](threshold_tuning.png)

**Feature importance**

![Feature importance](feature_importance.png)

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn
- Jupyter Notebook

## Project Structure

```
├── Loan_approval.ipynb        # Full notebook: cleaning, EDA, modelling, evaluation
├── loan_approval_data.csv     # Dataset
├── model_comparison.png
├── confusion_matrices.png
├── roc_curve.png
├── threshold_tuning.png
├── feature_importance.png
└── README.md
```

## How to Run

1. Clone the repository:
   ```
   git clone https://github.com/HeyPiyush19/creditwise-loan-approval.git
   cd creditwise-loan-approval
   ```
2. Install the libraries:
   ```
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter
   ```
3. Open the notebook:
   ```
   jupyter notebook Loan_approval.ipynb
   ```
4. Run all cells.

## Author

**Piyush Chaurasiya**
BCA Final Year Student | Aspiring Data Analyst & AI/ML Engineer
GitHub: [HeyPiyush19](https://github.com/HeyPiyush19)
