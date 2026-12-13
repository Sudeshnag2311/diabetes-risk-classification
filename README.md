# Diabetes Risk Classification

Predicting diabetes with Logistic Regression, Random Forest and KNN on an imbalanced dataset of 100,000 patients.

## Code
The full code is in the notebook: [diabetes_prediction.ipynb](diabetes_prediction.ipynb)

## Dataset
- 100,000 patient records, 9 columns: gender, age, hypertension, heart disease, smoking history, BMI, HbA1c level, blood glucose level, diabetes (target)
- Only 8.5% of patients have diabetes, so the data is imbalanced

## Steps
1. Data checks: missing values, class balance, outliers
2. Cleaning: removed 18 rows with gender "Other" and 3,854 duplicate rows
3. One-hot encoding for gender and smoking history
4. Stratified 80/20 train-test split
5. BMI outliers capped (limits learned from the training data only)
6. Scaling with StandardScaler (fitted on the training data only) for Logistic Regression and KNN
7. Trained 3 models and compared them

## Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.8835 | 0.4225 | 0.8726 | 0.5693 | 0.9594 |
| Random Forest | 0.9569 | 0.7568 | 0.7541 | 0.7555 | 0.9647 |
| KNN | 0.9593 | 0.8807 | 0.6226 | 0.7295 | 0.9034 |

## Conclusion
- Random Forest gave the best balance (highest F1-score and ROC-AUC).
- Logistic Regression found the most diabetic patients (highest recall), which matters in screening, but it gives more false alarms.
- Accuracy alone is misleading here because 91.5% of patients are non-diabetic.

## Tools
Python, Pandas, NumPy, Matplotlib, Scikit-learn
