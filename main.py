from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from feature_engineering_agent import (
    FeatureEngineeringAgent,
    FeatureEngineeringConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Feature Engineering Agent on a CSV dataset."
    )

    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input CSV file. If omitted, a demo dataset will be used.",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="target",
        help="Target column name.",
    )
    parser.add_argument(
        "--problem-type",
        type=str,
        default="classification",
        choices=["classification", "regression"],
        help="ML problem type.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="feature_outputs",
        help="Directory to save engineered outputs.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test split ratio.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save artifacts to disk.",
    )

    return parser.parse_args()


def load_demo_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": ["A001", "A002", "A003", "A004", "A005", "A006", "A007", "A008"],
            "age": [23, 35, None, 29, 41, 37, 31, 46],
            "income": [50000, 72000, 68000, 59000, 81000, 79000, 61000, 93000],
            "city": [
                "Sydney",
                "Melbourne",
                "Sydney",
                "Brisbane",
                "Sydney",
                "OtherTown",
                "Melbourne",
                "Sydney",
            ],
            "signup_date": [
                "2024-01-01",
                "2024-02-15",
                "2024-03-20",
                "2024-03-25",
                None,
                "2024-04-10",
                "2024-04-22",
                "2024-05-03",
            ],
            "is_premium": [True, False, True, False, True, False, True, True],
            "review_text": [
                "Very good product and fast shipping",
                "Average",
                "Loved it, will buy again",
                None,
                "Bad packaging but decent quality",
                "Excellent service",
                "Fast delivery and nice support",
                "Premium quality and beautiful design",
            ],
            "target": [1, 0, 1, 0, 1, 1, 0, 1],
        }
    )


def load_data(input_path: str | None) -> pd.DataFrame:
    if input_path is None:
        print("No input CSV provided. Using demo dataset.\n")
        return load_demo_data()

    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    if path.suffix.lower() != ".csv":
        raise ValueError("Currently only CSV input is supported.")

    print(f"Loading dataset from: {path}\n")

    try:
        df = pd.read_csv(path)
        if df.shape[1] == 1:
            df = pd.read_csv(path, sep=";")
        return df
    except Exception as e:
        raise ValueError(f"Failed to read CSV file: {e}")


def split_data(
    df: pd.DataFrame,
    target_column: str,
    test_size: float,
    random_state: int,
    problem_type: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")

    stratify = None
    if problem_type == "classification":
        y = df[target_column]
        if y.nunique(dropna=True) > 1:
            stratify = y

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    return train_df, test_df


def print_dataset_info(df: pd.DataFrame, target_column: str) -> None:
    print("Dataset overview")
    print("-" * 50)
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Target column: {target_column}")
    print()


def print_result_summary(title: str, result: dict, agent: FeatureEngineeringAgent) -> None:
    print(title)
    print("-" * 50)
    print(agent.explain())
    print(f"X shape: {result['X'].shape}")
    print(f"y shape: {result['y'].shape}")
    print(f"First 10 feature names: {result['feature_names'][:10]}")
    print()


def main() -> None:
    args = parse_args()

    df = load_data(args.input)
    print_dataset_info(df, args.target)

    train_df, test_df = split_data(
        df=df,
        target_column=args.target,
        test_size=args.test_size,
        random_state=args.random_state,
        problem_type=args.problem_type,
    )

    print(f"Train shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}\n")

    config = FeatureEngineeringConfig(
        target_column=args.target,
        problem_type=args.problem_type,
        task_description="Predict the target variable from cleaned business data",
        save_artifacts=not args.no_save,
        output_dir=args.output_dir,
        random_state=args.random_state,
        use_llm_planner=True,
        llm_model="gpt-4o-mini",
    )

    agent = FeatureEngineeringAgent(config)

    train_result = agent.run(train_df, fit=True)
    print_result_summary("Train Feature Engineering Result", train_result, agent)


    test_result = agent.transform(test_df)
    print_result_summary("Test Feature Engineering Result", test_result, agent)


    if not args.no_save:
        test_output_dir = Path(args.output_dir) / "test_split_outputs"
        test_output_dir.mkdir(parents=True, exist_ok=True)

        train_result["X"].to_csv(Path(args.output_dir) / "X_train_engineered.csv", index=False)
        pd.DataFrame({args.target: train_result["y"]}).to_csv(
            Path(args.output_dir) / "y_train.csv", index=False
        )

        test_result["X"].to_csv(test_output_dir / "X_test_engineered.csv", index=False)
        pd.DataFrame({args.target: test_result["y"]}).to_csv(
            test_output_dir / "y_test.csv", index=False
        )

        print(f"Saved outputs to: {Path(args.output_dir).resolve()}\n")

    print("Feature Engineering Agent finished successfully.")


if __name__ == "__main__":
    main()