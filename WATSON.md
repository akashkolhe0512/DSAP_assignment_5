# IBM Watson deployment and retraining

Use your IBM Cloud account and an IBM watsonx.ai Studio project, runtime / Machine Learning service and deployment space. Availability and supported software specifications vary by account.

1. Create a project and upload the IBM CSV, train.py and dependencies. Run training in a notebook with a compatible scikit-learn version. Record the model comparison and package versions.
2. Create a deployment space linked to the Machine Learning service. Promote or register the fitted scikit-learn pipeline (the `pipeline` member in artifacts/model.joblib, not the enclosing dictionary) using a compatible runtime and model asset type. Create an online deployment. Use the generated scoring URL and its generated code sample to authenticate with an IAM bearer token and submit fields in the model feature order.
3. Test the scoring endpoint using a held-out employee. Save the deployment ID, HTTP response and screenshot, but never commit credentials.
4. Create a notebook job in the Studio project containing the retraining script. Schedule weekly or as required. Add a validation gate comparing cross-validation scores against the currently approved baseline before registering a replacement model. Promote and deploy only after approval; retain the prior model for rollback. Verify the job run and save its log.

This is a procedure, not a provisioned deployment or configured job. Account access and a supported runtime must be confirmed.
