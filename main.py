import numpy as np
import pandas as pd
from sklearn import linear_model, model_selection, metrics, preprocessing
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

EDUCATION_ORDER = {"Bachelor's": 0, "Master's": 1, "PhD": 2}

SINGLE_FEATURE = ['Years of Experience']


def load_data(path=BASE_DIR / "train.csv"):
    """Read the Kaggle file and drop every row that has a missing value."""
    data = pd.read_csv(path)
    data_clear = data.dropna()

    return data, data_clear


def prepare_features(data_clear):
    """Encode the categorical columns and return the features and the target."""
    data_clear = data_clear.copy()

    data_clear['Gender'] = preprocessing.LabelEncoder().fit_transform(data_clear['Gender'])
    data_clear['Education Level'] = data_clear['Education Level'].map(EDUCATION_ORDER)
    data_clear = pd.get_dummies(data_clear, columns=['Job Title'], drop_first=True)

    x = data_clear.drop('Salary', axis=1)
    y = data_clear['Salary']

    return x, y


def split(x, y, test_size=0.2, random_state=42):
    return model_selection.train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )


def score(model, x_test, y_test):
    """Root mean squared error in dollars, and R-squared."""
    y_pred = model.predict(x_test)

    rmse = np.sqrt(metrics.mean_squared_error(y_test, y_pred))
    r2 = metrics.r2_score(y_test, y_pred)

    return rmse, r2


def train_single_feature(x_train, y_train):
    model = linear_model.LinearRegression()
    model.fit(x_train[SINGLE_FEATURE], y_train)

    return model


def train_all_features(x_train, y_train):
    model = linear_model.LinearRegression()
    model.fit(x_train, y_train)

    return model


def main():
    data, data_clear = load_data()

    dropped = len(data) - len(data_clear)
    if dropped:
        print(f"Dropped {dropped} rows with missing values, {len(data_clear)} left.")

    data_clear.to_csv(BASE_DIR / "data_clear.csv", index=False)

    x, y = prepare_features(data_clear)
    x_train, x_test, y_train, y_test = split(x, y)

    # Model 1: years of experience only
    model_single = train_single_feature(x_train, y_train)
    rmse_single, r2_single = score(model_single, x_test[SINGLE_FEATURE], y_test)

    print("Single Feature (Years of Experience):")
    print(f"  RMSE : {rmse_single:,.0f}")
    print(f"  R2   : {r2_single:.4f}")

    # Model 2: every column
    model_multi = train_all_features(x_train, y_train)
    rmse_multi, r2_multi = score(model_multi, x_test, y_test)

    print("\nMultiple Features (All):")
    print(f"  RMSE : {rmse_multi:,.0f}")
    print(f"  R2   : {r2_multi:.4f}")

    print("\n--- Comparison ---")
    print(f"Single  -> RMSE: {rmse_single:,.0f} | R2: {r2_single:.4f}")
    print(f"Multiple -> RMSE: {rmse_multi:,.0f} | R2: {r2_multi:.4f}")

    if r2_multi > r2_single:
        joblib.dump(model_multi, BASE_DIR / "Salary_Prediction_model.pkl")
        print("\nBest Model: Multiple Features (saved)")
    else:
        joblib.dump(model_single, BASE_DIR / "Salary_Prediction_model.pkl")
        print("\nBest Model: Single Feature (saved)")


if __name__ == "__main__":
    main()
