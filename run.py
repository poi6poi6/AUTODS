#!/usr/bin/env python3
"""
AUTODS runner with Verification Agent support.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path


def create_example_dataset(output_path: str = "_example_data_temp.csv") -> str:
    """Generate a small example classification dataset."""
    print("📊 Step 1: Generating sample dataset...")

    np.random.seed(42)
    n_samples = 100

    data = {
        "customer_id": np.arange(1, n_samples + 1),
        "age": np.random.randint(20, 70, n_samples),
        "income": np.random.randint(30000, 150000, n_samples),
        "credit_score": np.random.randint(300, 850, n_samples),
        "purchase_history": np.random.randint(0, 100, n_samples),
        "target": np.random.randint(0, 2, n_samples),
    }

    df = pd.DataFrame(data)

    # Add some missing values / abnormal values for testing
    df.loc[np.random.choice(len(df), 5, replace=False), "age"] = np.nan
    df.loc[np.random.choice(len(df), 3, replace=False), "income"] = 999999

    df.to_csv(output_path, index=False)
    print(f"✓ Dataset saved to: {output_path}")
    print(f"✓ Shape: {df.shape}\n")
    return output_path


def build_llm_report_fn():
    """
    Optional LLM report generator.
    Returns None if langchain/openai dependency is unavailable.
    """
    try:
        import json
        from langchain_openai import ChatOpenAI

        def llm_report_fn(report: dict) -> str:
            llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

            prompt = f"""
You are a verification analyst for an automated data science pipeline.

Here is the validation report in JSON:
{json.dumps(report, ensure_ascii=False, indent=2)}

Please write a concise verification report with:
1. Overall validation result
2. Critical errors
3. Important warnings
4. Step handoff risks
5. Recommended fixes

Return plain English text.
"""
            return llm.invoke(prompt).content

        print("✓ LLM verification report enabled\n")
        return llm_report_fn

    except Exception:
        print("⚠ LLM verification report disabled (missing dependency or config)\n")
        return None


def main() -> int:
    print("\n" + "=" * 80)
    print("🚀 AUTODS RUNNER")
    print("=" * 80 + "\n")

    # Step 1: create example data
    data_path = create_example_dataset("_example_data_temp.csv")

    # Step 2: import pipeline
    print("⏳ Step 2: Loading AutoDSPipeline...")
    try:
        from autods_complete_pipeline import AutoDSPipeline
        print("✓ AutoDSPipeline loaded successfully\n")
    except ImportError as e:
        print(f"❌ Failed to import AutoDSPipeline: {e}")
        return 1

    # Step 3: optional LLM report function
    llm_report_fn = build_llm_report_fn()

    # Step 4: configure pipeline
    print("🔧 Step 3: Configuring pipeline...")
    output_dir = "./autods_pipeline_output"

    pipeline = AutoDSPipeline(
        data_path=data_path,
        target_column="target",
        problem_type="classification",
        output_dir=output_dir,
        random_state=42,
        enable_verification=True,
        llm_report_fn=llm_report_fn,
    )

    print("✓ Pipeline configured\n")

    # Step 5: run
    print("=" * 80)
    print("▶ Running full pipeline with verification")
    print("=" * 80 + "\n")

    try:
        result = pipeline.run()

        print("\n" + "=" * 80)
        print("✅ Pipeline finished successfully")
        print("=" * 80)
        print(json.dumps(result, indent=2, ensure_ascii=False))

        print("\n📁 Key outputs:")
        print(f"  - Report markdown: {Path(output_dir) / '06_reports' / 'report.md'}")
        print(f"  - Report json: {Path(output_dir) / '06_reports' / 'report.json'}")
        print(f"  - Verification markdown: {Path(output_dir) / '06_reports' / 'verification_report.md'}")
        print(f"  - Verification json: {Path(output_dir) / '06_reports' / 'verification_report.json'}")

        return 0

    except Exception as e:
        print(f"\n❌ Pipeline execution failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())