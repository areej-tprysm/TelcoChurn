
import mlflow
import numpy as np

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.pipeline import get_data, NUM_COLS, build_pipeline
from src.features import add_features


EXPERIMENT_NAME = "Telco-Churn-Day9-Model-Comparison"

CV = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


def make_baseline_pipeline(model, cat_cols):
    preprocessor = ColumnTransformer([
        ("num", "passthrough", NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])

    return Pipeline([
        ("pre", preprocessor),
        ("model", model)
    ])


def make_boost_pipeline(model, cat_cols):
    preprocessor = ColumnTransformer([
        ("num", "passthrough", NUM_COLS),
        ("cat", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), cat_cols),
    ], verbose_feature_names_out=False)

    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("pre", preprocessor),
        ("model", model)
    ])


def main():
    X_train, X_test, y_train, y_test = get_data()

    cat_cols = [
        c for c in X_train.columns
        if c not in NUM_COLS
    ]

    # All candidate models
    models = {
        "Dummy Classifier": make_baseline_pipeline(
            DummyClassifier(strategy="most_frequent"),
            cat_cols
        ),

        "Logistic Regression": build_pipeline(
            cat_cols, C=1.0
        ),

        "Logistic Regression Tuned": build_pipeline(
            cat_cols, C=1.96
        ),

        "Decision Tree": make_baseline_pipeline(
            DecisionTreeClassifier(
                max_depth=5,
                random_state=42
            ),
            cat_cols
        ),

        "KNN": make_baseline_pipeline(
            KNeighborsClassifier(n_neighbors=5),
            cat_cols
        ),

        "LightGBM": make_boost_pipeline(
            LGBMClassifier(random_state=42, verbose=-1),
            cat_cols
        ),

        "CatBoost": make_boost_pipeline(
            CatBoostClassifier(
                random_seed=42,
                verbose=0,
                allow_writing_files=False
            ),
            cat_cols
        )
    }

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    results = []

    for name, model in models.items():
        print(f"\nTraining and evaluating: {name}")

        # Cross-validation PR-AUC on training data
        cv_scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=CV,
            scoring="average_precision",
            n_jobs=1
        )

        # Fit on the complete training set
        model.fit(X_train, y_train)

        # Evaluate on untouched test data
        probabilities = model.predict_proba(X_test)[:, 1]

        test_pr_auc = average_precision_score(
            y_test, probabilities
        )

        test_roc_auc = roc_auc_score(
            y_test, probabilities
        )

        cv_mean = float(cv_scores.mean())
        cv_std = float(cv_scores.std())

        # Log each model as a separate MLflow run
        with mlflow.start_run(run_name=name):
            mlflow.log_param("model_name", name)
            mlflow.log_param("cv_folds", 5)
            mlflow.log_param("random_state", 42)

            mlflow.log_metric("cv_pr_auc_mean", cv_mean)
            mlflow.log_metric("cv_pr_auc_std", cv_std)
            mlflow.log_metric("test_pr_auc", test_pr_auc)
            mlflow.log_metric("test_roc_auc", test_roc_auc)

        results.append((name, cv_mean, cv_std, test_pr_auc))

        print(f"CV PR-AUC: {cv_mean:.4f} ± {cv_std:.4f}")
        print(f"Test PR-AUC: {test_pr_auc:.4f}")
        print(f"Test ROC-AUC: {test_roc_auc:.4f}")

    # Sort by cross-validation PR-AUC
    results.sort(key=lambda x: x[1], reverse=True)

    print("\n========== MODEL COMPARISON ==========")
    print("Model | CV PR-AUC | Test PR-AUC")

    for name, cv_mean, cv_std, test_score in results:
        print(
            f"{name} | "
            f"{cv_mean:.4f} ± {cv_std:.4f} | "
            f"{test_score:.4f}"
        )

    print("\nBest model by CV PR-AUC:", results[0][0])


if __name__ == "__main__":
    main()
