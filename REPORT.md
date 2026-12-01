# Final technical report — Employee Attrition Analytics Platform

## Objective
Predict employee attrition and summarize workforce patterns to support voluntary retention initiatives.

## Data and preprocessing
Use the IBM HR attrition dataset with Yes/No target. Remove identifiers and constant features, impute missing values, scale numeric features and one-hot encode categorical features inside a fitted pipeline. Split 80/20 with stratification and use five-fold stratified cross-validation on training data only.

## Methods
Logistic regression provides a linear probabilistic baseline; random forest captures nonlinear interactions; a multilayer perceptron learns nonlinear representations. Gaussian Naive Bayes applies Bayes' rule with conditional feature independence and Gaussian likelihood assumptions. LDA models class separation with a shared covariance estimate; shrinkage reduces instability.

## Evaluation
Compare accuracy, precision, recall, F1 and ROC-AUC. Select by cross-validation ROC-AUC. Actual metrics: pending real dataset execution; see artifacts/metrics.csv after training. Do not interpret model probabilities as calibrated unless calibration is evaluated.

## Architecture
CSV → preprocessing → model comparison → saved model → FastAPI and Streamlit. IBM deployment and scheduled retraining require account setup (WATSON.md).

## Dashboard and business implications
Attrition and retention rates, department comparison, demographics and held-out risk groups support investigation and voluntary support programs. The dataset is a snapshot, so temporal trends cannot be established. Evaluate fairness across demographic groups before any operational use; never use risk scores to penalize individuals.

## Results and limitations
Insert actual metrics, dashboard screenshots, deployment response and scheduled job evidence after execution. Expected benefit is earlier identification of workforce issues; no measured organizational impact is claimed.
