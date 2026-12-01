# Employee Attrition Analytics Platform — Unit 5

A Python HR analytics project comparing logistic regression, random forest, neural networks, Gaussian Naive Bayes and linear discriminant analysis. It selects the model by training-only five-fold cross-validation ROC-AUC and evaluates on a held-out test set. Risk bands are illustrative, not validated employment decisions.

## Quick start
1. Obtain the IBM HR Employee Attrition CSV (`WA_Fn-UseC_-HR-Employee-Attrition.csv`). Place it in this folder; do not commit private employee data.
2. `python -m pip install -r requirements.txt`
3. `python train.py --data WA_Fn-UseC_-HR-Employee-Attrition.csv`
4. `streamlit run dashboard.py`
5. In another terminal: `uvicorn api:app --reload` and open http://127.0.0.1:8000/docs.

Google Colab: upload this project and the CSV, install dependencies with `%pip install -r requirements.txt` and run `!python train.py --data WA_Fn-UseC_-HR-Employee-Attrition.csv` from the project folder. Run the dashboard and API locally for easiest access.

## Deliverables
- train.py: model comparison, saved model, metrics and held-out risk scoring
- dashboard.py: interactive HR KPIs, demographic and department comparisons, prediction form
- api.py: local REST prediction endpoint
- WATSON.md: cloud deployment and scheduled retraining procedure
- REPORT.md: technical report template with verified-results placeholders
- EXECUTIVE.md: executive presentation outline

No real dataset or IBM credentials were provided with this assignment. Model metrics, deployment and scheduled job status must be verified by running the project. No cloud deployment is claimed.
