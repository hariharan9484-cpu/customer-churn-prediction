# Customer churn prediction

Prepared for Hariharan. The project estimates churn risk for a telecom customer and evaluates a threshold for retention outreach. Start with **Customer_Churn_Report.pdf** for findings and **Customer_Churn.ipynb** for the full analysis. Notebook outputs are included.

## Run the analysis

1. Clone this repository or extract its ZIP, then place your authorized copy of the assignment dataset at `data/churn-ml-data.csv` (create the `data` folder first). Open a terminal in the folder containing this README. Use Python 3.12 (the analysis ran on 3.12.16).
2. Create an environment with `python -m venv .venv`. On Windows PowerShell, activate it with `.\.venv\Scripts\Activate.ps1`. On Linux or macOS, run `source .venv/bin/activate`.
3. Install the pinned analytical packages and the notebook interface.

   ```sh
   python -m pip install -r requirements.txt
   python -m pip install jupyterlab ipykernel
   python -m ipykernel install --user --name churn-project --display-name "Python (churn project)"
   python -m jupyterlab Customer_Churn.ipynb
   ```

4. Select **Python (churn project)** in JupyterLab and use **Restart Kernel and Run All Cells**. Running from the extracted project folder keeps the relative paths valid. Execution regenerates both files in `outputs/` and displays the audit, plots, tuning results and final metrics. Save the notebook to retain its refreshed outputs.

## Files and versions

| File | Contents |
|---|---|
| data/churn-ml-data.csv | Local input required for reruns. Use the dataset supplied with the assignment. |
| Customer_Churn.ipynb | Executed analysis, explanation, source references and export logic |
| Customer_Churn_Report.pdf | Findings, evaluation figures, recommendations, limitations and appendix |
| outputs/customer_scores.csv | Generated locally when the notebook runs. Contains one churn probability and outreach flag per source row. |
| outputs/churn_classifier.joblib | Evaluated preprocessing and classifier pipeline, numeric threshold and positive class |
| requirements.txt | Analytical dependencies pinned to the execution versions |

NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, Matplotlib 3.10.8, joblib 1.5.3 and threadpoolctl 3.6.0. JupyterLab and ipykernel provide the interface for interactive reruns. The split, folds, stochastic estimators and permutation analysis use seed **42**.

## Interpret the scores

`source_row` is one-based and excludes the CSV header. It is a row reference, not a customer identifier. `score_basis` distinguishes training out-of-fold scores from final held-out scores. Training fold scores use the configuration selected on the training set; only the reserved rows support the final performance estimate. `contact_flag` uses the full-precision operating threshold learned under a 4:1 missed-churn to false-alarm cost assumption. The probability describes the supplied binary outcome; no time horizon is documented.

## Score a new batch

Use the pinned environment. Supply the same 19 predictor headers, including nominal area codes. Load only a trusted model file. The exported pipeline was trained on the training partition; the probability for a training row scored anew can therefore differ from its exported out-of-fold probability.

```python
import joblib
import pandas as pd

bundle = joblib.load("outputs/churn_classifier.joblib")
accounts = pd.read_csv("new_customers.csv", dtype={"Area code": "string"})
pipeline = bundle["pipeline"]
features = accounts.loc[:, pipeline.feature_names_in_]
positive = list(pipeline.classes_).index(bundle["positive_class"])
accounts["churn_probability"] = pipeline.predict_proba(features)[:, positive]
accounts["contact_flag"] = accounts["churn_probability"] >= bundle["threshold"]
accounts.to_csv("new_customer_scores.csv", index=False)
```

The assignment brief, column definitions and supplied CSV are the primary sources. The notebook and report identify the software used and the assumptions behind the operating decision.
