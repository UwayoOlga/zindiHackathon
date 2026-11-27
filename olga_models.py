"""Compare Olga's SVM and decision-tree models for the Zindi challenge.

Run from this directory with:
    python olga_models.py Train.csv

If Test.csv and climate_features.csv are beside the training file, the script
also writes one submission CSV per model.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

TARGET = "is_climate_sensitive"
ID_COL = "ID"
SEED = 42
N_SPLITS = 5


def load_dataset(path, climate_path=None):
    """Load a competition CSV and merge the optional climate enrichment."""
    data = pd.read_csv(path)
    if ID_COL not in data:
        raise ValueError(f"{path} must contain an {ID_COL!r} column.")

    if climate_path is not None:
        climate = pd.read_csv(climate_path)
        if ID_COL not in climate:
            raise ValueError(f"{climate_path} must contain an {ID_COL!r} column.")
        if "deathdate" in climate:
            climate = climate.drop(columns="deathdate")
        data = data.merge(
            climate,
            on=ID_COL,
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        unmatched = int((data["_merge"] != "both").sum())
        data = data.drop(columns="_merge")
        if unmatched:
            raise ValueError(
                f"{unmatched} records in {path} have no matching climate features."
            )

    if "deathdate" in data:
        dates = pd.to_datetime(data["deathdate"], errors="raise")
        data["day_of_year"] = dates.dt.day_of_year
        data["year"] = dates.dt.year
        data["month"] = dates.dt.month
        angle = 2 * np.pi * data["day_of_year"] / 365.25
        data["day_of_year_sin"] = np.sin(angle)
        data["day_of_year_cos"] = np.cos(angle)
        data["temperature_range"] = (
            data["max_temperature"] - data["min_temperature"]
        )
        data["is_rainy_day_current"] = (data["precipitation"] > 0).astype(int)
        data = data.drop(columns="deathdate")

    if "age" in data:
        data["age_log"] = np.log1p(data["age"])
        data["is_infant"] = (data["age"] < 1).astype(int)
        data["is_under5"] = (data["age"] < 5).astype(int)
        data["is_elderly"] = (data["age"] >= 65).astype(int)
    if "zone" in data:
        data["zone_rural"] = (data["zone"] == "Rural").astype(int)
    if "gender" in data:
        data["gender_male"] = (data["gender"] == "Male").astype(int)

    return data


def make_pipeline(model, scale_numeric, numeric_columns, categorical_columns):
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        *(
                            [("scaler", StandardScaler())]
                            if scale_numeric
                            else []
                        ),
                    ]
                ),
                numeric_columns,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def make_model_pipelines(numeric_columns, categorical_columns):
    return {
        "baseline_logistic_regression": make_pipeline(
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
            ),
            scale_numeric=True,
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
        ),
        "svm": make_pipeline(
            CalibratedClassifierCV(
                estimator=SVC(
                    kernel="rbf",
                    C=1.0,
                    class_weight="balanced",
                    random_state=SEED,
                ),
                method="sigmoid",
                cv=5,
                ensemble=False,
            ),
            scale_numeric=True,
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
        ),
        "decision_tree": make_pipeline(
            DecisionTreeClassifier(
                criterion="entropy",
                max_depth=4,
                min_samples_leaf=60,
                min_samples_split=60,
                random_state=SEED,
            ),
            scale_numeric=False,
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
        ),
        "extra_trees": make_pipeline(
            ExtraTreesClassifier(
                n_estimators=600,
                min_samples_leaf=40,
                max_features=0.8,
                n_jobs=-1,
                random_state=SEED,
            ),
            scale_numeric=False,
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
        ),
        "gradient_boosting": make_pipeline(
            GradientBoostingClassifier(
                n_estimators=300,
                max_depth=1,
                learning_rate=0.03,
                min_samples_leaf=20,
                random_state=SEED,
            ),
            scale_numeric=False,
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
        ),
    }


def best_f1_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + np.finfo(float).eps)
    )
    return float(thresholds[int(np.argmax(f1_values))])


def evaluate_and_submit(train_path, test_path=None, climate_path=None):
    train = load_dataset(train_path, climate_path)
    if TARGET not in train:
        raise ValueError(
            f"{train_path} must contain the target column {TARGET!r}."
        )

    y = train[TARGET]
    if set(y.dropna().unique()) != {0, 1} or y.isna().any():
        raise ValueError(f"{TARGET!r} must contain both binary labels 0 and 1.")

    X = train.drop(
        columns=[TARGET, ID_COL, "location"],
        errors="ignore",
    )
    numeric_columns = X.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = [
        column for column in X.columns if column not in numeric_columns
    ]

    if "location" not in train:
        raise ValueError(
            "Location is required for grouped validation because most test "
            "locations are unseen during training."
        )
    groups = train["location"]
    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )
    pipelines = make_model_pipelines(numeric_columns, categorical_columns)
    oof_predictions = {}

    for name, pipeline in pipelines.items():
        oof_probabilities = cross_val_predict(
            pipeline,
            X,
            y,
            cv=cv,
            groups=groups,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        oof_predictions[name] = oof_probabilities

        threshold = best_f1_threshold(y, oof_probabilities)
        f1_at_half = f1_score(y, oof_probabilities >= 0.5)
        auc = roc_auc_score(y, oof_probabilities)
        competition_score = 0.6 * f1_at_half + 0.4 * auc
        f1_at_tuned_threshold = f1_score(y, oof_probabilities >= threshold)
        tuned_score = 0.6 * f1_at_tuned_threshold + 0.4 * auc
        print(
            f"{name}: "
            f"OOF F1@0.50={f1_at_half:.4f}, "
            f"ROC-AUC={auc:.4f}, "
            f"score@0.50={competition_score:.4f}, "
            f"OOF F1@{threshold:.3f}={f1_at_tuned_threshold:.4f}, "
            f"score@tuned={tuned_score:.4f} "
            "(threshold selected on these OOF predictions)"
        )

        if test_path is not None and name != "baseline_logistic_regression":
            test = load_dataset(test_path, climate_path)
            test_X = test.drop(
                columns=["location"],
                errors="ignore",
            )
            missing_columns = set(X.columns) - set(test_X.columns)
            extra_columns = set(test_X.columns) - set(X.columns) - {ID_COL}
            if missing_columns or extra_columns:
                raise ValueError(
                    "Train/test feature columns differ. "
                    f"Missing from test: {sorted(missing_columns)}; "
                    f"extra in test: {sorted(extra_columns)}."
                )
            pipeline.fit(X, y)
            test_probabilities = pipeline.predict_proba(test_X[X.columns])[:, 1]
            submission = pd.DataFrame(
                {
                    ID_COL: test[ID_COL],
                    "TargetF1": (test_probabilities >= threshold).astype(int),
                    "TargetRAUC": test_probabilities,
                }
            )
            output_path = Path(train_path).resolve().parent / (
                f"olga_{name}_demographic_submission.csv"
            )
            submission.to_csv(output_path, index=False)
            print(f"Saved {output_path}")

    if "extra_trees" in pipelines and "gradient_boosting" in pipelines:
        blend_weight = 0.6
        blended_oof = (
            blend_weight * oof_predictions["extra_trees"]
            + (1 - blend_weight) * oof_predictions["gradient_boosting"]
        )
        blend_threshold = best_f1_threshold(y, blended_oof)
        blend_f1 = f1_score(y, blended_oof >= blend_threshold)
        blend_auc = roc_auc_score(y, blended_oof)
        blend_score = 0.6 * blend_f1 + 0.4 * blend_auc
        print(
            "tree_blend (60% Extra Trees + 40% Gradient Boosting): "
            f"OOF F1@{blend_threshold:.3f}={blend_f1:.4f}, "
            f"ROC-AUC={blend_auc:.4f}, "
            f"score@tuned={blend_score:.4f} "
            "(threshold selected on these OOF predictions)"
        )

        if test_path is not None:
            test = load_dataset(test_path, climate_path)
            test_X = test.drop(columns=["location"], errors="ignore")
            test_probabilities = (
                blend_weight
                * pipelines["extra_trees"].predict_proba(test_X[X.columns])[:, 1]
                + (1 - blend_weight)
                * pipelines["gradient_boosting"].predict_proba(
                    test_X[X.columns]
                )[:, 1]
            )
            submission = pd.DataFrame(
                {
                    ID_COL: test[ID_COL],
                    "TargetF1": (test_probabilities >= blend_threshold).astype(int),
                    "TargetRAUC": test_probabilities,
                }
            )
            output_path = Path(train_path).resolve().parent / (
                "olga_tree_blend_demographic_submission.csv"
            )
            submission.to_csv(output_path, index=False)
            print(f"Saved {output_path}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_csv", nargs="?", default="Train.csv")
    parser.add_argument("--test", help="Optional test CSV for submission creation.")
    parser.add_argument(
        "--climate",
        help="Optional climate feature CSV; defaults to climate_features.csv "
        "beside the training file when present.",
    )
    args = parser.parse_args()

    train_path = Path(args.train_csv)
    if not train_path.is_file():
        parser.error(f"Training file not found: {train_path}")

    climate_path = Path(args.climate) if args.climate else (
        train_path.resolve().parent / "climate_features.csv"
    )
    if not climate_path.is_file():
        if args.climate:
            parser.error(f"Climate feature file not found: {climate_path}")
        print(f"Climate feature file not found at {climate_path}; continuing without it.")
        climate_path = None

    test_path = Path(args.test) if args.test else train_path.resolve().parent / "Test.csv"
    if not test_path.is_file():
        test_path = None

    evaluate_and_submit(train_path, test_path, climate_path)


if __name__ == "__main__":
    main()
