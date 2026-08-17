# Customer Churn Prediction Using Machine Learning

This project analyses customer churn in a telecommunications dataset and builds machine-learning models to identify customers who are likely to leave. It covers data cleaning, exploratory data analysis, preprocessing, class balancing, model training, evaluation, hyperparameter tuning, feature importance, and SHAP explainability.

## Project Objectives

- Explore the main factors associated with customer churn.
- Prepare customer data for machine-learning analysis.
- Compare multiple classification algorithms.
- Evaluate the models using suitable classification metrics.
- Tune a Random Forest model using GridSearchCV.
- Explain the model's predictions using feature importance and SHAP.

## Dataset

The project uses the **Telco Customer Churn** dataset contained in:

`WA_Fn-UseC_-Telco-Customer-Churn.csv`

The dataset contains customer demographic information, subscribed services, account information, charges, contract details, and the target variable `Churn`.

## Machine-Learning Models

The following classification models were developed and compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. XGBoost

## Methodology

The notebook follows these main stages:

1. Import the required Python libraries.
2. Load and inspect the customer-churn dataset.
3. Check data types, missing values, and duplicate records.
4. Convert `TotalCharges` to a numeric variable and replace missing values with its median.
5. Remove the `customerID` field.
6. Convert the target variable `Churn` into binary values.
7. Encode categorical variables using label encoding.
8. Split the data into 80% training data and 20% testing data using stratification.
9. Balance the training data using SMOTE.
10. Standardise the features using `StandardScaler`.
11. Train and compare the four classification models.
12. Tune the Random Forest model using five-fold GridSearchCV.
13. Analyse feature importance and SHAP values.
14. Export the trained models, results, and visualisations.

## Model Results

The following results are recorded in `model_comparison.csv`:

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.7800 | 0.5856 | 0.5856 | 0.5856 | 0.8252 |
| Logistic Regression | 0.7516 | 0.5234 | 0.7166 | 0.6050 | 0.8223 |
| XGBoost | 0.7700 | 0.5613 | 0.6123 | 0.5857 | 0.8074 |
| Decision Tree | 0.7147 | 0.4660 | 0.5134 | 0.4885 | 0.6502 |

Random Forest achieved the highest ROC AUC in the initial model comparison. Logistic Regression achieved the highest recall and F1 score among the four initial models.

## Important Features

The leading features in the exported Random Forest feature-importance results include:

- `TotalCharges`
- `MonthlyCharges`
- `Contract`
- `tenure`
- `OnlineSecurity`
- `TechSupport`

The complete results are available in `feature_importance.csv` and `feature_importance.png`.

## Visualisations

The repository includes visualisations covering:

- Customer churn distribution
- Gender and churn
- Contract type and churn
- Internet service and churn
- Payment method and churn
- Monthly charges distribution
- Monthly charges and churn
- Tenure distribution
- Tenure and churn
- Correlation heatmap
- ROC curves
- Confusion matrix
- Feature importance
- SHAP summary and bar plots

## Repository Files

| File | Description |
|---|---|
| `Code.ipynb` | Complete data analysis and machine-learning notebook |
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | Customer-churn dataset |
| `model_comparison.csv` | Model evaluation results |
| `feature_importance.csv` | Random Forest feature-importance values |
| `logistic_regression.joblib` | Saved Logistic Regression model |
| `decision_tree.joblib` | Saved Decision Tree model |
| `random_forest.joblib` | Saved initial Random Forest model |
| `xgboost.joblib` | Saved XGBoost model |
| `best_random_forest.joblib` | Saved tuned Random Forest model |
| `*.png` | Exported charts and model-explanation figures |

## Technologies Used

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Imbalanced-learn
- SHAP
- Joblib

## How to Run the Project

1. Clone or download this repository.
2. Open a terminal in the project folder.
3. Install the required packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn shap joblib jupyter
```

4. Start Jupyter Notebook:

```bash
jupyter notebook
```

5. Open `Code.ipynb`.
6. Run the notebook cells in order.

Keep the dataset in the same folder as the notebook so that this command works correctly:

```python
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
```

## Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 score
- ROC AUC
- Classification report
- Confusion matrix
- ROC curve

## Author

**Vinothini Krishnasamy**  
MSc Data Science, Coventry University

## Acknowledgement

The project uses the publicly available IBM Telco Customer Churn dataset for educational analysis.
