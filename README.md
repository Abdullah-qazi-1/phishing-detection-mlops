# Phishing website detection

A batch classifier for website features. Upload a CSV of extracted features and the application returns a prediction for each row. It does not visit websites or accept a list of raw URLs.

**Python · scikit-learn · FastAPI · MLflow · DagsHub · Docker**

[Dataset schema](Network_Data/phisingData.csv) · [Training pipeline](networksecurity/pipeline/training_pipeline.py) · [API implementation](app.py) · [Example output](prediction_output/output.csv)

## From training to prediction

| Stage | Input | Output |
| --- | --- | --- |
| Prepare | Training records | Validated and transformed features |
| Train | Prepared features and labels | Tuned classifiers and experiment results in MLflow and DagsHub |
| Save | Selected classifier and fitted transformations | `model.pkl` and `preprocessor.pkl` |
| Predict | Uploaded CSV and saved artifacts | One prediction per row, shown in an HTML table and saved to `prediction_output/output.csv` |

The training pipeline separates validation, transformation and model fitting. The API uses the saved preprocessor and model together so prediction inputs follow the same transformations as training data.

## Local setup

```bash
git clone https://github.com/Abdullah-qazi-1/End-to-End-Mloops-Project-.git
cd End-to-End-Mloops-Project-
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux.

```bash
python -m pip install -r requirements.txt
```

Set `MONGODB_URL_KEY` in a local environment file for your configured training data source. Keep credentials out of version control. Configure experiment tracking before training.

Run the following command from the repository root.

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8080
```

Open [the local API documentation](http://127.0.0.1:8080/docs). Keep the server local because the training route starts a full training job.

## Try a batch prediction

1. Check that `final_model/preprocessor.pkl` and `final_model/model.pkl` exist and come from a trusted training run. If missing, use `GET /train` after configuring the data source and tracking service.
2. In `POST /predict`, upload a small CSV matching the training features. The API drops the optional `Result` column before inference.
3. Inspect `predicted_column` in the returned table. The server also writes `prediction_output/output.csv`, replacing the previous output.

## Evaluation

The sample output illustrates the response format. It does not establish accuracy. For a reproducible comparison, record the split, model version, precision, recall and false-positive count on the same labeled holdout for each run.


### Reproducible offline benchmark

The bundled CSV contains 11,055 rows and 30 features. The independent benchmark removes 5,206 identical rows and keeps identical feature vectors in the same split, including conflicting labels. Models are compared using three-fold grouped cross-validation on training data only; the holdout is reserved for final evaluation.

| Candidate | Training CV macro-F1 |
| --- | ---: |
| Logistic regression | 92.15% |
| Random forest | 95.04% |

**Selected model: Random forest.** On 1,169 held-out rows: accuracy **95.98%**, macro-F1 **95.98%**, macro-precision **95.97%**, macro-recall **96.01%**. Confusion matrix (original -1/1 labels mapped to 0/1; rows actual, columns predicted): `[[574, 29], [18, 548]]`. The benchmark is a static dataset evaluation, not a claim about live phishing detection or the deployed API.

Run independently of MongoDB, AWS and DagsHub using Python and the evaluated package versions:

```bash
python -m pip install pandas==2.2.3 scikit-learn==1.8.0
python benchmark.py
```

[Benchmark code](benchmark.py) · [Measured results](benchmark-results.json)
