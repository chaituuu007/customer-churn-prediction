# Customer Churn Prediction


<p align="center">
  <img src="assets/project-overview.svg" alt="customer churn prediction project overview" width="100%">
</p>


<p align="center">
  <img src="assets/project-overview.svg" alt="customer churn prediction project overview" width="100%">
</p>

This repository contains two learning workflows for exploring customer churn:

1. A notebook at the repository root demonstrating a Logistic Regression classification workflow.
2. A structured Python project in `Customer_Churn_Prediction_Project/` with a script, dataset, requirements file, report and output folder.

## Project workflow

- Inspect customer subscription data.
- Prepare numeric and categorical features.
- Encode categorical variables and scale numeric variables.
- Split data into training and test sets.
- Train a Logistic Regression classifier.
- Evaluate predictions using classification metrics and visualizations.
- Generate customer churn probabilities and risk categories.

## Quick start: structured project

Open a terminal in the project directory:

```bash
cd Customer_Churn_Prediction_Project
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install requirements and run:

```bash
python -m pip install -r requirements.txt
python src/churn_model.py
```

The script reads the sample CSV from the project's `data/` folder and writes generated files to `outputs/`.

## Notebook

Open `customer_churn_prediction.ipynb` from the repository root in Jupyter Notebook or Google Colab. The notebook uses the dataset stored at `Customer_Churn_Prediction_Project/data/customer_churn_sample.csv`.

## Dataset and limitations

The bundled sample has only 15 records. This is suitable for demonstrating the workflow, not for estimating real-world model performance. Precision, recall, F1 and ROC-AUC can be unstable on such a small test set. Do not present this model as production-ready or use its predictions to make actual customer decisions.

## Technologies

Python, Pandas, NumPy, scikit-learn, Matplotlib and Jupyter Notebook.
