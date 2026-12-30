import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# The saved model is the single-feature one, so the example is one number.
EXAMPLE_YEARS = 5


def load_model(path=BASE_DIR / "Salary_Prediction_model.pkl"):
    return joblib.load(path)


def predict_salary(model, years=EXAMPLE_YEARS):
    example = pd.DataFrame({'Years of Experience': [years]})

    return float(model.predict(example)[0])


if __name__ == "__main__":
    model = load_model()
    print(f"Predicted Salary: ${predict_salary(model):,.0f}")
