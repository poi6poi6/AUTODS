=== AUTODS Verification Report ===
Pipeline Valid: True
Errors: 0
Warnings: 12
Infos: 78

[INFO] 01_understanding - Found file: data_profile.json
[INFO] 01_understanding - JSON parsed successfully: data_profile.json
[INFO] 01_understanding - Found file: data_quality_report.json
[INFO] 01_understanding - JSON parsed successfully: data_quality_report.json
[INFO] 01_understanding - Found file: data_understanding_metadata.json
[INFO] 01_understanding - JSON parsed successfully: data_understanding_metadata.json
[INFO] 01_understanding - Found file: data_understanding_summary.json
[INFO] 01_understanding - JSON parsed successfully: data_understanding_summary.json
[INFO] 01_understanding - Found file: target_analysis.json
[INFO] 01_understanding - JSON parsed successfully: target_analysis.json
[WARNING] 01_understanding - data_understanding_summary.json missing suggested key: 'summary'
[INFO] 02_cleaning - Found file: cleaned_data.csv
[INFO] 02_cleaning - CSV loaded successfully: cleaned_data.csv, shape=(97, 6)
[INFO] 02_cleaning - Found file: cleaning_report.json
[INFO] 02_cleaning - JSON parsed successfully: cleaning_report.json
[WARNING] 02_cleaning - cleaning_report.json missing suggested key: 'cleaning_actions'
[INFO] 03_feature_engineering - Found file: feature_metadata.json
[INFO] 03_feature_engineering - JSON parsed successfully: feature_metadata.json
[INFO] 03_feature_engineering - Found file: feature_summary.json
[INFO] 03_feature_engineering - JSON parsed successfully: feature_summary.json
[INFO] 03_feature_engineering - Found file: llm_plan.json
[INFO] 03_feature_engineering - JSON parsed successfully: llm_plan.json
[INFO] 03_feature_engineering - Found file: preprocessor.joblib
[INFO] 03_feature_engineering - Artifact exists: preprocessor.joblib
[INFO] 03_feature_engineering - Found file: X_engineered.csv
[INFO] 03_feature_engineering - CSV loaded successfully: X_engineered.csv, shape=(97, 3)
[INFO] 03_feature_engineering - Found file: X_train.csv
[INFO] 03_feature_engineering - CSV loaded successfully: X_train.csv, shape=(77, 3)
[INFO] 03_feature_engineering - Found file: X_test.csv
[INFO] 03_feature_engineering - CSV loaded successfully: X_test.csv, shape=(20, 3)
[INFO] 03_feature_engineering - Found file: y.csv
[INFO] 03_feature_engineering - CSV loaded successfully: y.csv, shape=(97, 1)
[INFO] 03_feature_engineering - Found file: y_train.csv
[INFO] 03_feature_engineering - CSV loaded successfully: y_train.csv, shape=(77, 1)
[INFO] 03_feature_engineering - Found file: y_test.csv
[INFO] 03_feature_engineering - CSV loaded successfully: y_test.csv, shape=(20, 1)
[WARNING] 03_feature_engineering - feature_metadata.json missing suggested key: 'feature_count'
[WARNING] 03_feature_engineering - feature_summary.json missing suggested key: 'summary'
[WARNING] 03_feature_engineering - llm_plan.json missing suggested key: 'plan'
[INFO] 04_modelling - Found file: best_model.joblib
[INFO] 04_modelling - Artifact exists: best_model.joblib
[INFO] 04_modelling - Found file: best_model_feature_importance.csv
[INFO] 04_modelling - CSV loaded successfully: best_model_feature_importance.csv, shape=(3, 2)
[INFO] 04_modelling - Found file: best_model_metrics.json
[INFO] 04_modelling - JSON parsed successfully: best_model_metrics.json
[INFO] 04_modelling - Found file: best_model_predictions.csv
[INFO] 04_modelling - CSV loaded successfully: best_model_predictions.csv, shape=(20, 3)
[INFO] 04_modelling - Found file: diagnostics.json
[INFO] 04_modelling - JSON parsed successfully: diagnostics.json
[INFO] 04_modelling - Found file: leaderboard.csv
[INFO] 04_modelling - CSV loaded successfully: leaderboard.csv, shape=(5, 18)
[INFO] 04_modelling - Found file: llm_plan.json
[INFO] 04_modelling - JSON parsed successfully: llm_plan.json
[INFO] 04_modelling - Found file: modelling_metadata.json
[INFO] 04_modelling - JSON parsed successfully: modelling_metadata.json
[INFO] 04_modelling - Found file: modelling_summary.json
[INFO] 04_modelling - JSON parsed successfully: modelling_summary.json
[WARNING] 04_modelling - best_model_metrics.json missing suggested key: 'best_model'
[WARNING] 04_modelling - diagnostics.json missing suggested key: 'status'
[WARNING] 04_modelling - modelling_metadata.json missing suggested key: 'task_type'
[WARNING] 04_modelling - modelling_summary.json missing suggested key: 'summary'
[WARNING] 04_modelling - llm_plan.json missing suggested key: 'plan'
[INFO] 05_evaluation - Found file: evaluation_comparison_table.csv
[INFO] 05_evaluation - CSV loaded successfully: evaluation_comparison_table.csv, shape=(5, 18)
[INFO] 05_evaluation - Found file: evaluation_summary.json
[INFO] 05_evaluation - JSON parsed successfully: evaluation_summary.json
[WARNING] 05_evaluation - evaluation_summary.json missing suggested key: 'summary'
[INFO] 06_reports - Found file: pipeline_report_input.json
[INFO] 06_reports - JSON parsed successfully: pipeline_report_input.json
[INFO] 06_reports - Found file: report.json
[INFO] 06_reports - JSON parsed successfully: report.json
[INFO] 06_reports - Found file: report.md
[INFO] 06_reports - Text file is non-empty: report.md
[WARNING] 06_reports - report.json missing suggested key: 'report'
[INFO] handoff - Found file: cleaned_data.csv
[INFO] handoff - CSV loaded successfully: cleaned_data.csv, shape=(97, 6)
[INFO] handoff - Found file: X_engineered.csv
[INFO] handoff - CSV loaded successfully: X_engineered.csv, shape=(97, 3)
[INFO] handoff - Found file: X_test.csv
[INFO] handoff - CSV loaded successfully: X_test.csv, shape=(20, 3)
[INFO] handoff - Found file: y_test.csv
[INFO] handoff - CSV loaded successfully: y_test.csv, shape=(20, 1)
[INFO] handoff - Found file: best_model_predictions.csv
[INFO] handoff - CSV loaded successfully: best_model_predictions.csv, shape=(20, 3)
[INFO] handoff - Found file: best_model_metrics.json
[INFO] handoff - JSON parsed successfully: best_model_metrics.json
[INFO] handoff - Found file: evaluation_summary.json
[INFO] handoff - JSON parsed successfully: evaluation_summary.json
[INFO] handoff - Found file: pipeline_report_input.json
[INFO] handoff - JSON parsed successfully: pipeline_report_input.json