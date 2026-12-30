<p align="center">
  <img src="https://raw.githubusercontent.com/MazenMohamed20/MazenMohamed20/main/assets/32-repo-salary-prediction.png" alt="salary-prediction" width="100%">
</p>

# Salary Prediction

Predict annual salary from years of experience with linear regression, and test whether adding more features helps.

This is a small supervised-learning project from the SyntecxHub machine learning track (Week 1). It is a learning project on a 375-row dataset, not a production model.

## The question

Given an employee's profile (years of experience, education level, gender, job title), how well can a linear model predict their salary? The script trains two models on the same split and keeps the better one:

1. **Single feature:** `Years of Experience` only.
2. **All features:** experience, gender, education level and one-hot encoded job title.

## Results

Measured on a held-out 20% split (75 rows, `random_state=42`). Re-running `main.py` on the data in this repository reproduces these numbers.

| Model | RMSE | R² |
| --- | --- | --- |
| Years of Experience only | 15,551 | 0.8991 |
| All features | 18,858 | 0.8517 |

The single-feature model wins, so that is the one saved to `Salary_Prediction_model.pkl`. The all-features model most likely loses because one-hot encoding job titles creates 170+ sparse columns for only 298 training rows. That explanation is a hypothesis; the repository does not test it.

## Data and preprocessing

- Source: the Kaggle salary prediction dataset (`train.csv`, 375 rows, 6 columns).
- 12 missing values are present; rows with any missing value are dropped, leaving 373 (saved as `data_clear.csv`).
- `Gender`: label encoded. `Education Level`: ordinal (Bachelor's 0, Master's 1, PhD 2). `Job Title`: one-hot encoded with the first level dropped.

## Stack

Python, pandas, NumPy, scikit-learn, joblib.

## Repository layout

```
main.py                         training and comparison script
predict.py                      loads the saved model and predicts one example
tests/test_pipeline.py          tests for the data, the features and the scores
requirements.txt                pandas, numpy, scikit-learn and joblib
Salary_Prediction_model.pkl     saved single-feature model
train.csv                       raw dataset
data_clear.csv                  dataset after dropping missing rows
.github/workflows/tests.yml     runs the tests on every push
```

## Run it locally

```bash
git clone https://github.com/MazenMohamed20/Syntecxhub_Salary_Prediction.git
cd Syntecxhub_Salary_Prediction
pip install -r requirements.txt
```

Both scripts read and write their files next to themselves, so they run from any directory without edits.

```bash
python main.py      # train, compare, save the better model
python predict.py   # predicts salary for 5 years of experience
```

`predict.py` passes only `Years of Experience`, so it works with the saved single-feature model. For the example of 5 years it prints `$65,634`. The saved `.pkl` was written with scikit-learn 1.8.0; another version loads it with an `InconsistentVersionWarning` but the prediction is the same, and re-running `main.py` replaces it with one from your own version.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests run on the data in this repository: the 375-row file, the 373 rows left after dropping missing values, no text columns left after encoding, `Education Level` mapped to 0/1/2, the job title one-hot columns, the documented 298/75 split, and both README scores reproduced (15,551 and R² 0.8991 for experience alone, 18,858 and R² 0.8517 for all features). They also load the saved model and check it still predicts `$65,634` for 5 years.

`.github/workflows/tests.yml` runs them on every push to `main` and on every pull request. A red run means either the data in `train.csv` changed or the pipeline no longer reproduces the numbers this README quotes.

## Limitations

- Small dataset and a single random split. There is no cross-validation, so the scores carry real uncertainty.
- Linear regression only. No regularisation or other model families were tried.
- The all-features model is not investigated beyond the comparison; the reason it loses is a hypothesis.

## Author

Mazen Mohamed Fayez, [@MazenMohamed20](https://github.com/MazenMohamed20)
