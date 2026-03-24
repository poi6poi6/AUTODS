"""
AutoDS Complete Data Science Pipeline

This module orchestrates the complete data science workflow by connecting
all agents in the proper order:

1. DataUnderstandingAgent - Analyze raw data characteristics
2. DataCleaningAgent - Clean and preprocess data
3. FeatureEngineeringAgent - Create and transform features
4. ModellingAgent - Train and evaluate models
5. EvaluationAgent - Compare and select best model
6. ReportGenerator - Generate comprehensive report
7. VerificationAgent - Validate step outputs and handoffs, stop pipeline on error

Data Flow:
Raw Data
  ↓
Understanding → Understand raw data
  ↓
Cleaning → Clean data
  ↓
FeatureEngineering → Transform features
  ↓
Modelling → Train and evaluate models
  ↓
Evaluation → Evaluate and select best model
  ↓
ReportGenerator → Generate comprehensive report
  ↓
Verification → Validate structure and consistency
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

# Import all agents
from data_understanding_agent import AgentConfig as UnderstandingConfig
from data_understanding_agent import DataUnderstandingAgent

from data_cleaning_agent import DataCleaningAgent

from feature_engineering_agent import (
    FeatureEngineeringConfig,
    FeatureEngineeringAgent,
)

from modelling_agent import (
    ModellingConfig,
    ModellingAgent,
)

from evaluation import (
    EvaluationConfig,
    EvaluationAgent,
)

from multi_agent_report_generator_standalone import (
    ReportGeneratorConfig,
    ReportGenerator,
)

from verification_agent import VerificationAgent, VerificationError


class AutoDSPipeline:
    """
    Automated Data Science Pipeline

    Orchestrates the complete workflow from raw data to final model selection
    and report generation, ensuring data consistency across all stages.
    """

    def __init__(
        self,
        data_path: str,
        target_column: str,
        problem_type: str = "classification",
        output_dir: str = "./autods_pipeline_output",
        random_state: int = 42,
        enable_verification: bool = True,
        llm_report_fn=None,
    ):
        """
        Initialize the AutoDS Pipeline

        Args:
            data_path: Path to raw data file (CSV or Parquet)
            target_column: Name of the target column
            problem_type: "classification" or "regression"
            output_dir: Base directory for all outputs
            random_state: Random seed for reproducibility
            enable_verification: Whether to enable the verification agent
            llm_report_fn: Optional callable(report_dict) -> str for LLM report generation
        """
        self.data_path = data_path
        self.target_column = target_column
        self.problem_type = problem_type
        self.random_state = random_state
        self.base_output_dir = Path(output_dir)

        # Create output directories for each stage
        self.understanding_output = self.base_output_dir / "01_understanding"
        self.cleaning_output = self.base_output_dir / "02_cleaning"
        self.feature_output = self.base_output_dir / "03_feature_engineering"
        self.modelling_output = self.base_output_dir / "04_modelling"
        self.evaluation_output = self.base_output_dir / "05_evaluation"
        self.report_output = self.base_output_dir / "06_reports"

        for dir_path in [
            self.understanding_output,
            self.cleaning_output,
            self.feature_output,
            self.modelling_output,
            self.evaluation_output,
            self.report_output,
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)

        # Store intermediate results
        self.raw_data: Optional[pd.DataFrame] = None
        self.understanding_result: Optional[Dict[str, Any]] = None
        self.cleaned_data: Optional[pd.DataFrame] = None
        self.cleaning_report: Optional[Dict[str, Any]] = None
        self.X_train: Optional[pd.DataFrame] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_train: Optional[pd.Series] = None
        self.y_test: Optional[pd.Series] = None
        self.feature_engineering_summary: Optional[Dict[str, Any]] = None
        self.modelling_result: Optional[Dict[str, Any]] = None
        self.evaluation_result: Optional[Dict[str, Any]] = None
        self.final_report: Optional[Dict[str, Any]] = None

        # Verification
        self.enable_verification = enable_verification
        self.verifier = (
            VerificationAgent(
                pipeline_root=self.base_output_dir,
                llm_report_fn=llm_report_fn,
                fail_on_error=True,
            )
            if enable_verification
            else None
        )

        print("=" * 80)
        print("🚀 AutoDS Complete Data Science Pipeline Initialized")
        print("=" * 80)
        print(f"📁 Data Path: {data_path}")
        print(f"🎯 Target Column: {target_column}")
        print(f"📊 Problem Type: {problem_type}")
        print(f"📂 Output Directory: {output_dir}")
        print(f"🛡️ Verification Enabled: {enable_verification}")

    def _verify_step(self, validate_fn, step_name: str) -> Dict[str, Any]:
        """
        Run verification after each step and stop pipeline if critical errors are found.
        """
        if not self.enable_verification or self.verifier is None:
            return {
                "is_valid": True,
                "summary": {"error_count": 0, "warning_count": 0, "info_count": 0},
                "issues": [],
            }

        print(f"  🔍 Verifying {step_name}...")
        report = self.verifier.verify_or_raise(validate_fn, step_name)
        print(
            f"  ✓ Verification passed for {step_name} "
            f"(errors={report['summary']['error_count']}, "
            f"warnings={report['summary']['warning_count']})"
        )
        return report

    def run(self) -> Dict[str, Any]:
        """
        Execute the complete pipeline with step-by-step verification.

        Returns:
            Dictionary with pipeline execution results
        """
        print("\n" + "=" * 80)
        print("▶️  STARTING AUTODS PIPELINE EXECUTION")
        print("=" * 80)

        try:
            # Step 1: Data Understanding
            print("\n[Step 1/6] 📖 Running Data Understanding Agent...")
            self.raw_data, self.understanding_result = self._run_understanding()
            self._verify_step(self.verifier.validate_understanding, "Step 1 - Data Understanding")

            # Step 2: Data Cleaning
            print("\n[Step 2/6] 🧹 Running Data Cleaning Agent...")
            self.cleaned_data, self.cleaning_report = self._run_cleaning()
            self._verify_step(self.verifier.validate_cleaning, "Step 2 - Data Cleaning")

            # Step 3: Feature Engineering
            print("\n[Step 3/6] ⚙️  Running Feature Engineering Agent...")
            (
                self.X_train,
                self.X_test,
                self.y_train,
                self.y_test,
                self.feature_engineering_summary,
            ) = self._run_feature_engineering()
            self._verify_step(self.verifier.validate_feature_engineering, "Step 3 - Feature Engineering")

            # Step 4: Modelling
            print("\n[Step 4/6] 🤖 Running Modelling Agent...")
            self.modelling_result = self._run_modelling()
            self._verify_step(self.verifier.validate_modelling, "Step 4 - Modelling")

            # Step 5: Evaluation
            print("\n[Step 5/6] 📊 Running Evaluation Agent...")
            self.evaluation_result = self._run_evaluation()
            self._verify_step(self.verifier.validate_evaluation, "Step 5 - Evaluation")

            # Step 6: Report Generation
            print("\n[Step 6/6] 📝 Generating Final Report...")
            self.final_report = self._run_report_generation()
            self._verify_step(self.verifier.validate_reports, "Step 6 - Report Generation")

            # Final handoff verification
            print("\n[Final Check] 🔗 Verifying step handoffs...")
            self._verify_step(self.verifier.validate_handoffs, "Final - Handoff Validation")

            # Full verification report
            full_report = self.verifier.validate_all() if self.verifier else {
                "is_valid": True,
                "summary": {"error_count": 0, "warning_count": 0, "info_count": 0},
                "issues": [],
            }

            verification_text = (
                self.verifier.generate_llm_verification_report(full_report)
                if self.verifier
                else "Verification disabled."
            )

            verification_report_path = self.report_output / "verification_report.md"
            verification_json_path = self.report_output / "verification_report.json"

            with open(verification_report_path, "w", encoding="utf-8") as f:
                f.write(verification_text)

            with open(verification_json_path, "w", encoding="utf-8") as f:
                json.dump(full_report, f, ensure_ascii=False, indent=2)

            print("\n" + "=" * 80)
            print("✅ PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
            print("=" * 80)

            self._print_summary()

            return {
                "status": "success",
                "raw_data_shape": str(self.raw_data.shape) if self.raw_data is not None else "N/A",
                "cleaned_data_shape": str(self.cleaned_data.shape) if self.cleaned_data is not None else "N/A",
                "training_set_shape": str(self.X_train.shape) if self.X_train is not None else "N/A",
                "test_set_shape": str(self.X_test.shape) if self.X_test is not None else "N/A",
                "best_model": self.evaluation_result.get("best_model_name") if self.evaluation_result else None,
                "output_directory": str(self.base_output_dir),
                "verification_valid": full_report["is_valid"],
                "verification_errors": full_report["summary"]["error_count"],
                "verification_warnings": full_report["summary"]["warning_count"],
                "verification_report_path": str(verification_report_path),
                "verification_json_path": str(verification_json_path),
            }

        except VerificationError as e:
            print(f"\n🛑 Pipeline stopped by Verification Agent: {str(e)}")
            raise

        except Exception as e:
            print(f"\n❌ Pipeline Execution Failed: {str(e)}")
            import traceback
            traceback.print_exc()
            raise

    def _run_understanding(self) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Step 1: Run DataUnderstandingAgent

        INPUT: Raw data file path
        OUTPUT: Raw DataFrame + Understanding metadata

        PURPOSE: Analyze raw data characteristics, identify data quality issues
        """
        print("  ⏳ Loading raw data...")
        df = pd.read_csv(self.data_path)
        print(f"  ✓ Raw data loaded: {df.shape}")

        config = UnderstandingConfig(
            data_path=self.data_path,
            output_dir=str(self.understanding_output),
            target_column=self.target_column,
            problem_type=self.problem_type,
            dataset_name="AutoDS_Dataset",
            random_state=self.random_state,
        )

        agent = DataUnderstandingAgent(config)
        result = agent.run()

        print("  ✓ Data Understanding complete")
        print(f"    📊 Columns: {len(df.columns)}")
        print(f"    📈 Rows: {len(df)}")
        print(f"    💾 Output: {self.understanding_output}/")

        return df, result

    def _run_cleaning(self) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Step 2: Run DataCleaningAgent

        INPUT: Raw DataFrame from Step 1
        OUTPUT: Cleaned DataFrame + Cleaning report
        """
        print("  ⏳ Initializing DataCleaningAgent...")
        agent = DataCleaningAgent(
            name="DataCleaner",
            output_dir=str(self.cleaning_output),
        )

        print(f"  ⏳ Input data shape: {self.raw_data.shape}")
        cleaned_df = agent.execute(self.raw_data)
        print(f"  ✓ Output data shape: {cleaned_df.shape}")

        cleaned_path = self.cleaning_output / "cleaned_data.csv"
        cleaned_df.to_csv(cleaned_path, index=False)

        report = agent.get_cleaning_report()

        print("  ✓ Data Cleaning complete")
        print(f"    🗑️  Rows removed: {report['cleaning_summary']['rows_removed']}")
        print(f"    📈 Data retention: {report['cleaning_summary']['data_retention_percentage']:.1f}%")
        print(f"    💾 Output: {self.cleaning_output}/")

        return cleaned_df, report

    def _run_feature_engineering(
        self,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, Dict[str, Any]]:
        """
        Step 3: Run FeatureEngineeringAgent

        INPUT: Cleaned DataFrame from Step 2
        OUTPUT: X_train, X_test, y_train, y_test + Feature summary
        """
        print("  ⏳ Initializing FeatureEngineeringAgent...")

        config = FeatureEngineeringConfig(
            target_column=self.target_column,
            problem_type=self.problem_type,
            task_description="AutoDS Feature Engineering",
            save_artifacts=True,
            output_dir=str(self.feature_output),
            random_state=self.random_state,
        )

        agent = FeatureEngineeringAgent(config)

        print(f"  ⏳ Input data shape: {self.cleaned_data.shape}")

        result = agent.run(self.cleaned_data)

        if not isinstance(result, dict):
            raise TypeError(
                f"FeatureEngineeringAgent.run() must return a dict, got {type(result)}"
            )

        required_keys = ["X", "y", "summary", "metadata", "preprocessor"]
        missing_keys = [k for k in required_keys if k not in result]
        if missing_keys:
            raise KeyError(
                f"FeatureEngineeringAgent output missing required keys: {missing_keys}"
            )

        X = result["X"]
        y = result["y"]
        summary = result["summary"]
        metadata = result["metadata"]
        preprocessor = result["preprocessor"]

        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"Expected result['X'] to be pd.DataFrame, got {type(X)}")

        if isinstance(y, pd.DataFrame):
            if y.shape[1] != 1:
                raise ValueError(f"Expected single-column y DataFrame, got shape {y.shape}")
            y = y.iloc[:, 0]

        if not isinstance(y, pd.Series):
            raise TypeError(f"Expected result['y'] to be pd.Series, got {type(y)}")

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=self.random_state,
            stratify=y if self.problem_type == "classification" else None,
        )


        self.X_engineered = X
        self.y_full = y
        self.preprocessor = preprocessor
        self.feature_metadata = metadata

        X_train.to_csv(self.feature_output / "X_train.csv", index=False)
        X_test.to_csv(self.feature_output / "X_test.csv", index=False)
        y.to_frame(name=self.target_column).to_csv(self.feature_output / "y.csv", index=False)
        y_train.to_frame(name=self.target_column).to_csv(self.feature_output / "y_train.csv", index=False)
        y_test.to_frame(name=self.target_column).to_csv(self.feature_output / "y_test.csv", index=False)

        print("  ✓ Feature Engineering complete")
        print(f"    📊 Engineered shape: {X.shape}")
        print(f"    📊 Training shape: {X_train.shape}")
        print(f"    📊 Test shape: {X_test.shape}")
        print(f"    ✨ Features: {X_train.shape[1]}")
        print(f"    💾 Output: {self.feature_output}/")

        return X_train, X_test, y_train, y_test, summary

    def _run_modelling(self) -> Dict[str, Any]:
        """
        Step 4: Run ModellingAgent

        INPUT: X_train, X_test, y_train, y_test from Step 3
        OUTPUT: Trained models + Modelling metadata
        """
        print("  ⏳ Initializing ModellingAgent...")

        config = ModellingConfig(
            target_column=self.target_column,
            problem_type=self.problem_type,
            task_description="AutoDS Modelling",
            output_dir=str(self.modelling_output),
            random_state=self.random_state,
        )

        agent = ModellingAgent(config)

        print(f"  ⏳ Training set shape: {self.X_train.shape}")
        print(f"  ⏳ Test set shape: {self.X_test.shape}")

        result = agent.run(
            X_train=self.X_train,
            X_test=self.X_test,
            y_train=self.y_train,
            y_test=self.y_test,
        )

        print("  ✓ Modelling complete")
        print(f"    🤖 Models trained: {result.get('model_count', 'N/A')}")
        print(f"    🏆 Best model: {result.get('best_model_name', 'N/A')}")
        print(f"    💾 Output: {self.modelling_output}/")

        return result

    def _run_evaluation(self) -> Dict[str, Any]:
        """
        Step 5: Run EvaluationAgent

        INPUT: Modelling artifacts from Step 4
        OUTPUT: Model comparison + Best model selection
        """
        print("  ⏳ Initializing EvaluationAgent...")

        config = EvaluationConfig(
            modelling_output_dir=str(self.modelling_output),
            output_dir=str(self.evaluation_output),
            save_artifacts=True,
        )

        agent = EvaluationAgent(config)
        result = agent.run()

        print("  ✓ Evaluation complete")
        print(f"    🏆 Best model: {result.get('best_model_name', 'N/A')}")
        print(f"    📈 Primary metric: {result.get('primary_metric', 'N/A')}")
        print(f"    💾 Output: {self.evaluation_output}/")

        return result

    def _run_report_generation(self) -> Dict[str, Any]:
        """
        Step 6: Run ReportGenerator

        INPUT: All previous results and artifacts
        OUTPUT: Comprehensive final report
        """
        print("  ⏳ Initializing ReportGenerator...")

        config = ReportGeneratorConfig(
            understanding_output_dir=str(self.understanding_output),
            cleaning_output_dir=str(self.cleaning_output),
            feature_output_dir=str(self.feature_output),
            modelling_output_dir=str(self.modelling_output),
            evaluation_output_dir=str(self.evaluation_output),
            output_dir=str(self.report_output),
        )

        agent = ReportGenerator(config)

        # -------------------------------------------------
        # Build pipeline_report_input.json for ReportGenerator
        # -------------------------------------------------
        pipeline_report_input = {
            "pipeline": {
                "data_path": self.data_path,
                "target_column": self.target_column,
                "problem_type": self.problem_type,
                "random_state": self.random_state,
                "output_dir": str(self.base_output_dir),
            },
            "understanding": self.understanding_result if self.understanding_result is not None else {},
            "cleaning": self.cleaning_report if self.cleaning_report is not None else {},
            "feature_engineering": self.feature_engineering_summary if self.feature_engineering_summary is not None else {},
            "modelling": self.modelling_result if self.modelling_result is not None else {},
            "evaluation": self.evaluation_result if self.evaluation_result is not None else {},
        }

        json_path = self.report_output / "pipeline_report_input.json"

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(pipeline_report_input, f, ensure_ascii=False, indent=2, default=str)

        # -------------------------------------------------
        # Run ReportGenerator with required json_path argument
        # -------------------------------------------------
        result = agent.run(str(json_path))

        print("  ✓ Report generation complete")
        print(f"    📄 Markdown Report: {self.report_output / 'report.md'}")
        print(f"    📊 JSON Report: {self.report_output / 'report.json'}")
        print(f"    📥 Report Input: {json_path}")
        print(f"    💾 Output: {self.report_output}/")

        return result

    def _print_summary(self):
        """Print a comprehensive summary of the pipeline execution."""
        print("\n" + "=" * 80)
        print("📊 PIPELINE EXECUTION SUMMARY")
        print("=" * 80)

        print("\n🔄 Data Progression Through Pipeline:")
        print(f"  1️⃣  Raw Data:          {self.raw_data.shape if self.raw_data is not None else 'N/A'}")
        print(f"  2️⃣  Cleaned Data:      {self.cleaned_data.shape if self.cleaned_data is not None else 'N/A'}")
        print(f"  3️⃣  Training Set:      {self.X_train.shape if self.X_train is not None else 'N/A'}")
        print(f"  4️⃣  Test Set:          {self.X_test.shape if self.X_test is not None else 'N/A'}")

        print("\n📁 Output Artifacts Generated:")
        print(f"  📂 Understanding:        {self.understanding_output}")
        print(f"  📂 Cleaning:             {self.cleaning_output}")
        print(f"  📂 Feature Engineering:  {self.feature_output}")
        print(f"  📂 Modelling:            {self.modelling_output}")
        print(f"  📂 Evaluation:           {self.evaluation_output}")
        print(f"  📂 Reports:              {self.report_output}")

        if self.enable_verification:
            print(f"  📂 Verification Report:  {self.report_output / 'verification_report.md'}")

        print("\n🎯 Pipeline Results:")
        if self.cleaning_report:
            print(
                f"  📊 Data Retention:       "
                f"{self.cleaning_report['cleaning_summary']['data_retention_percentage']:.1f}%"
            )
        if self.evaluation_result:
            print(f"  🏆 Best Model:           {self.evaluation_result.get('best_model_name', 'N/A')}")
            print(f"  📈 Primary Metric:       {self.evaluation_result.get('primary_metric', 'N/A')}")

        print("\n" + "=" * 80)


def main():
    """Example usage of the AutoDS Pipeline."""
    pipeline = AutoDSPipeline(
        data_path="your_data.csv",
        target_column="target",
        problem_type="classification",
        output_dir="./autods_pipeline_output",
        random_state=42,
        enable_verification=True,
        llm_report_fn=None,
    )

    result = pipeline.run()
    pipeline._print_summary()
    return result


if __name__ == "__main__":
    result = main()