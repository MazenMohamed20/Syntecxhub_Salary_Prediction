"""Tests for the training pipeline and the saved model.

Run from the repository root:

    python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."),
)

import main  # noqa: E402
import predict  # noqa: E402


class DataTests(unittest.TestCase):

    def setUp(self):
        self.data, self.data_clear = main.load_data()

    def test_raw_file_shape(self):
        self.assertEqual(self.data.shape, (375, 6))

    def test_rows_with_missing_values_are_dropped(self):
        self.assertEqual(len(self.data_clear), 373)
        self.assertEqual(int(self.data_clear.isnull().sum().sum()), 0)


class FeatureTests(unittest.TestCase):

    def setUp(self):
        _, data_clear = main.load_data()
        self.x, self.y = main.prepare_features(data_clear)

    def test_target_is_the_salary_column(self):
        self.assertEqual(self.y.name, "Salary")
        self.assertEqual(len(self.x), len(self.y))

    def test_no_text_columns_are_left(self):
        self.assertEqual(self.x.select_dtypes(include="object").shape[1], 0)

    def test_education_level_is_ordinal(self):
        self.assertEqual(sorted(self.x["Education Level"].unique()), [0, 1, 2])

    def test_job_title_is_one_hot_encoded(self):
        job_title_columns = [c for c in self.x.columns if c.startswith("Job Title_")]
        self.assertGreater(len(job_title_columns), 100)


class ModelTests(unittest.TestCase):

    def setUp(self):
        _, data_clear = main.load_data()
        x, y = main.prepare_features(data_clear)
        self.x_train, self.x_test, self.y_train, self.y_test = main.split(x, y)

    def test_split_is_the_documented_size(self):
        self.assertEqual(len(self.x_test), 75)
        self.assertEqual(len(self.x_train), 298)

    def test_single_feature_reproduces_the_readme(self):
        model = main.train_single_feature(self.x_train, self.y_train)
        rmse, r2 = main.score(model, self.x_test[main.SINGLE_FEATURE], self.y_test)

        self.assertAlmostEqual(rmse, 15551, delta=1)
        self.assertAlmostEqual(r2, 0.8991, places=4)

    def test_all_features_reproduce_the_readme(self):
        model = main.train_all_features(self.x_train, self.y_train)
        rmse, r2 = main.score(model, self.x_test, self.y_test)

        self.assertAlmostEqual(rmse, 18858, delta=1)
        self.assertAlmostEqual(r2, 0.8517, places=4)


class SavedModelTests(unittest.TestCase):

    def test_saved_model_predicts_the_documented_example(self):
        model = predict.load_model()

        self.assertAlmostEqual(predict.predict_salary(model), 65634, delta=1)


if __name__ == "__main__":
    unittest.main()
