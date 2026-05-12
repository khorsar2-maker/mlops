# Workshop Project Structure & Hands-On Goal

## Section 2 Modularizing the Workflow — Isolate Notebooks with desired template format.

### 2.1  Project Goal
This hands-on project focuses on transforming a single, end-to-end ML notebook into a modular pipeline, following real-world MLOps best practices on Databricks. You will:

- Break down the workflow into three clear stages: data ingestion, feature engineering, and model training
- Apply Spark DataFrames and Delta Lake for scalable, production-grade data processing
- Use template-based patterns (DLT, Feature Store) to ensure auditability, modularity, and reusability

The goal is to help you build maintainable, scalable, and production-ready ML pipelines by working through each stage independently and validating outputs at every step.


**Total time:** ~2 hour  
**Prerequisites:** Databricks workspace access, project stays in databricks. 

### 2.2  Why Modularize?

Modularizing your machine learning workflow brings several key benefits:

- **Maintainability:** Each stage (data ingestion, feature engineering, model training) is isolated, making it easier to debug, test, and update without affecting the entire pipeline.
- **Reusability:** Modular notebooks and functions can be reused across different projects or experiments, saving time and effort.
- **Collaboration:** Teams can work on different pipeline stages independently, improving productivity and reducing merge conflicts.

### 2.3  Why DLT for Data Pull?

- **Auditability:** Delta Live Tables (DLT) pipelines make it easy to track every step of your data flow. For instance, when you apply filters or quarantine bad records (see the quarantine logic in the data ingestion notebook), DLT keeps a record of what was changed and why—there will be no silent fail or silent filtered data, so you can always trace data issues. If a data source has any issue, you can directly trace back to the exact database, table, and even feature that caused the issue.
  
  For example, in `training_data_pull.ipynb`, you define validation rules as a dictionary:
  
  ```python
  validation_rules = {
      "age_valid": "age > 0",
      "bmi_valid": "bmi BETWEEN 10 AND 60",
      # ... more rules
  }
  
  You generate a quarantine filter and apply it:
  
  ```python
  quarantine_expr = quarantine_filter(validation_rules)
  quarantined_df = df.filter(f"NOT ({quarantine_expr})")
  clean_df = df.filter(quarantine_expr)
  ```
  
  You then save both clean and quarantined data separately:
  
  ```python
  clean_df.write.format("delta").mode("overwrite").saveAsTable("catalog.schema.clean_data")
  quarantined_df.write.format("delta").mode("overwrite").saveAsTable("catalog.schema.quarantine_data")
  ```
  
  This approach means every rule is explicit and tracked. If a data source changes (e.g., a column has unexpected values), you can immediately see which records failed which rule and why—they’re in the quarantine table. There are no “silent drops”—bad data isn’t just lost, it’s preserved for audit and debugging. Without this approach, bad records might be silently dropped or overwritten, making debugging much harder as pipelines grow or more people contribute.
  Also, by setting validation rules at the beginning of each cell, the logic is transparent and easy to follow. Making it intuitive for anyone (not just the project owner) to understand, debug, or extend the pipeline. This clarity accelerates onboarding and collaboration across teams.

- **Production Readiness:** DLT automates data validation and error handling. If a data quality rule fails, DLT can automatically move those records to a quarantine table, as shown in the data ingestion step. This means fewer manual fixes and more reliable pipelines.
  
  For example, with DLT you can define a table with validation and quarantine logic directly in the pipeline configuration. Here’s a template you can adapt for any data source:
  
  ```python
  rules = {
      # Integer range features
      "valid_GenHlth":    "(GenHlth BETWEEN 1 AND 5)",
      "valid_MentHlth":   "(MentHlth BETWEEN 0 AND 30)",
      "valid_PhysHlth":   "(PhysHlth BETWEEN 0 AND 30)",
      "valid_Age":        "(Age BETWEEN 1 AND 13)",
      "valid_Education":  "(Education BETWEEN 1 AND 6)",
      "valid_Income":     "(Income BETWEEN 1 AND 8)"
  }

  @dlt.view(name="raw_data")
  @dlt.expect_or_fail("not_empty", "1 = 1")  # If no data is returned, the pipeline stops with an error
  def raw_data():
      df = spark.sql(f"""
          select *
          from ...................................
      """)
      return df

  apply_dlt_quarantine_table("raw_data", "data", rules, keys=["unique_keys"])
  ```
  
  Once this is set up, DLT will automatically apply the rules to every new batch of data—including every aggregation or subset cell you define. Any records that fail validation are routed to the quarantine table without manual intervention. This automation ensures consistent data quality across all pipeline segments and eliminates the need for custom error-handling code—DLT handles it for you, making your pipeline robust and production-ready.

### 2.4  Why Spark DataFrames

- **Unified Data Processing:** Spark DataFrames let you use the same code for both small and massive datasets, whether you’re cleaning, joining, or transforming data. For example, in `training_data_pull.ipynb`, Spark DataFrames are used to join and filter millions of rows from Snowflake in seconds—something pandas would struggle with as data grows.
- **Performance:** DataFrames are optimized for distributed computation, so operations like filtering, aggregation, and joins run much faster than with pandas, which loads all data into memory and can crash or slow down with large datasets. 
  
  For example, if you have a huge CSV file (hundreds of GBs) that cannot fit into the memory of a single machine, pandas would give an out-of-memory error. With Spark:
  
  ```python
  from pyspark.sql import SparkSession
  spark = SparkSession.builder.getOrCreate()
  df = spark.read.csv("dbfs:/mnt/large_data/huge_file.csv", header=True, inferSchema=True)
  
  # Perform distributed operations
  result = (
      df.filter(df["value"] > 1000)
        .groupBy("category")
        .count()
  )
  result.show()
  ```
  Spark automatically splits the file into chunks and processes them in parallel across the cluster, so you can work with datasets much larger than the memory of any single machine.

- **Seamless Integration:** Spark DataFrames work natively with Delta Lake, DLT, and ML pipelines. In `Feature_Engineering.ipynb`, features are engineered and saved as Delta tables using DataFrame operations, enabling atomic writes and versioning—capabilities which pandas lacks.
  
  For example, you can save a DataFrame as a Delta table with:
  
  ```python
  df.write.format("delta").mode("overwrite").saveAsTable("catalog.schema.feature_table")
  ```
  This operation is atomic—either all data is written, or none is, preventing partial or corrupted writes. Delta Lake also tracks every change as a new version, so you can time travel to previous states or audit changes:
  
  ```python
  # Read a previous version of the table
  old_df = spark.read.format("delta").option("versionAsOf", 2).table("catalog.schema.feature_table")
  ```
  With pandas, saving to CSV or Parquet does not provide atomicity or versioning, so you risk partial writes and cannot easily roll back or audit changes.

- **Reproducibility:** DataFrame transformations are declarative and chainable, making your logic easy to read, test, and reproduce. 

For example, in `model_train.ipynb`, you can write:

  ```python
  df = (
      raw_df
      .select(selected_features)
      .filter(col("target").isNotNull())
      .withColumn("label", col("target").cast("int"))
  )
  train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
  ```
  This lets you assemble features, filter, cast, and split data in a single, reproducible pipeline.
  
  With pandas, you would need to write:
  
  ```python
  df = raw_df[selected_features].copy()
  df = df[df["target"].notnull()]
  df["label"] = df["target"].astype(int)
  train_df = df.sample(frac=0.8, random_state=42)
  test_df = df.drop(train_df.index)
  ```
  Each operation creates a new DataFrame in memory, which can quickly exhaust memory with large datasets. 
  Manual chaining increases the risk of mistakes (e.g., forgetting to copy, accidentally modifying data in place). 
  Pandas does not distribute computation, so performance drops and you may hit memory errors as data grows. Spark DataFrames, by contrast, optimize and execute the whole chain as a single distributed plan, making it more efficient, scalable, and reproducible.



### 2.5 Refactored Notebook Structure for training 
The workflow is to separated this `full_model_train.ipynb` into three domain mimic patterns similar to data ingestion, feature engineering, and model training notebooks under `src/components/`:

1. **Data Ingestion** (`data_ingestion/training_data_pull.ipynb`)
   - Connects to Snowflake and ingests raw tables using Spark SQL.
   - Applies cleaning, filtering, and unique ID generation.
   - Combines sources and saves the unified dataset as a Delta table.
   - Follows DLT-style quarantine and auditability patterns for bad data.

2. **Feature Engineering** (`feature_engineering/Feature_Engineering.ipynb`)
   - Reads the combined data from Delta tables.
   - Performs feature creation (BMI banding, risk scores, demographic encodings, etc.) using Spark (not pandas).
   - Saves engineered features as Delta tables and CSVs.
   - Creates and manages Feature Store tables for modular, reusable, and traceable feature groups (e.g., encoded, risk, demographic features).

3. **Model Training** (`model_training/model_train.ipynb`)
   - Loads engineered features from Feature Store tables using feature lookups, or directly from Delta tables if preferred.
   - Prepares data (splitting, assembling, scaling) using Spark ML.
   - Trains an XGBoost model, evaluates metrics, logs to MLflow, and registers the model.
   - Uses Spark ML pipeline patterns for reproducibility and demonstrates Feature Store-style feature lookups for training set creation.


### 2.6  Why Use a Template for Model Training?

Using a template-driven approach for model training brings several key benefits and ensures your workflow is robust, reproducible, and easy to maintain:

- **Reproducibility:** Every experiment follows the same clear steps—data loading, feature selection, splitting, training, and evaluation—so results are consistent and easy to reproduce.
- **Scalability:** The template leverages Spark DataFrames and ML pipelines, allowing you to handle both small and massive datasets without changing your code.
- **Auditability:** Each step (feature lookup, transformation, model training, evaluation, MLflow logging) is explicit and tracked, making it easy to debug, audit, and share results. Intermediate outputs (like validated data) are saved for traceability.

 ```python
table_name = f"{CATALOG}.{SCHEMA}.model_validation_data"

validation_df.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(table_name)
   ```

  > This step is necessary and model_validation_data serves for downstream model monitoring, detecting drift, and supporting auditability

- **Flexibility:** You can swap out models, features, or parameters by changing a few lines, without rewriting the workflow. The modular structure makes it easy to experiment and iterate.
- **Collaboration:** Teams can use the same template, reducing onboarding time and ensuring best practices are followed across projects.

**Step-by-Step Structure in the Model Training Notebook:**
1. **Set Experiment Parameters:** Define random seed, feature list, and model hyperparameters in parameterized cells for easy tuning and reproducibility.
2. **Load Data:** Read engineered features from Delta tables or Feature Store, ensuring a consistent and auditable data source.
3. **Data Validation and Saving:** Validate the data (e.g., check for nulls, outliers) and save the validated set for auditability and debugging.
4. **Data Preparation:** Split the data, assemble features, and scale as needed using Spark ML transformers, ensuring the pipeline is ready for training.
5. **Model Training:** Train the model (e.g., XGBoost, Logistic Regression) using the prepared data, with all steps tracked and repeatable.
6. **Evaluation and Metrics Logging:** Evaluate the model and log metrics to MLflow for tracking, comparison, and experiment management.
7. **Register Model:** Register the trained model in MLflow Model Registry for deployment and reproducibility.



> The notebook is structured so each cell represents a logical step, with reusable functions and clear markdown explanations. This makes it easy to follow, modify, extend, and share with your team.
> Final model training cell covers step4-6, and go to check the notebook in  https://dev.azure.com/ClevelandClinic/EA-Analytics/_git/eda_cdc_diab_health_ml_databricks  Azure devOps or  https://adb-8327051358258325.5.azuredatabricks.net/browse/folders/517363279983753?o=8327051358258325  databricks, the directory is: `/Workspace/eda_project/eda_cdc_diab_health_ml_databricks/files/src/components/model_training`, 


### 2.7 Hands-On Steps for training 
1. Navigate to ` /Workspace/Shared/eda_cdc_diab_health_src_pattern_hands_on ` in databricks and clone the project folder to your personal workspace.
2. Find and Review `full_model_train.ipynb` under project directory,to understand the end-to-end logic. 
3. Refactor the workflow into three modular notebooks: Data Ingestion, Feature Engineering, and Model Training.
4. Follow best practices:
   - Use Spark DataFrames for scalable operations.
   - Apply DLT-style data quality checks and quarantine logic for data ingestion.
   - Optionally use Feature Store for feature management and lookups.
   - This is focus on the template that works with Ops but will focus on dev environments, so all operation can be done in dev databricks workspace 
5. Run the notebooks in order and validate outputs.


> **Note:**
> - Pakages needed for project are already include into requirements.txt and retrieved in notebook.
> - you need go to  `config/ config.json` to change the variable, anywhere you see `username_cdc_diab_health`,  you need change the username to your own, forexample:`hum5_cdc_diab_health`, this will be your own configuration and later you can find your own schema and experiments.
> - use your personal cluster to run the notebooks, serverless do not support some of model register function with spark.
> - Reuseble functions are already integrates into each step of notebook under `src/component` at first couple cells so no worry about the config intergration as long as you modified the config.json
> - The solution notebook you can reference from  https://dev.azure.com/ClevelandClinic/EA-Analytics/_git/eda_cdc_diab_health_ml_databricks  in Azure devOps or  https://adb-8327051358258325.5.azuredatabricks.net/browse/folders/517363279983753?o=8327051358258325  in databricks, the directory is: `/Workspace/eda_project/eda_cdc_diab_health_ml_databricks/files/src/components`, so you can reference from it step by step to see what is the difference.


### 2.8 Hands-On Steps for inference

Everything in the inference workflow closely mirrors the training pipeline, but with several important differences:

- **Combined Steps:** The inference data pipeline merges data ingestion and feature engineering into a single streamlined process, rather than separating them into distinct notebooks.The workflow is ` Data Pull-> Data Quality Summary-> Feature Engineering`.
- **Temporary Tables:** All intermediate and output tables in inference are created as temporary tables (using `temporary=True` in DLT), so they are discarded after each run. This ensures no persistent data is left behind, unlike training, which writes permanent Delta tables for audit and lineage.
 ```python
   # Step 1: Tag records with quarantine logic
    @dlt.table(name=quarantine_temp_name, temporary=True, partition_cols=["is_quarantined"])
    # Clean data extraction
    @dlt.table(name=f"{base_name}", temporary=True, comment="Temporary clean snapshot for scoring")
    # Quarantine data extraction
    @dlt.table(name=f"{base_name}_quarantine", temporary=True, comment="Temporary quarantined snapshot for scoring")

```
> The table as long as it's not output table only exists in the DLT UI during each pipeline run and is not saved in Unity Catalog.

**Why use temporary tables for inference?**
- **Stateless and Ephemeral:** Inference pipelines are designed to be stateless and repeatable. Temporary tables ensure that each run starts fresh, with no leftover data from previous runs.
- **Memory and Storage Efficiency:** By not persisting intermediate results, you save storage space and avoid cluttering Unity Catalog with transient data that is only needed for the duration of the scoring job.
- **Security and Compliance:** Temporary tables reduce the risk of accidentally exposing sensitive inference results or intermediate data, since nothing is left behind after the run completes.
- **Operational Simplicity:** This approach keeps the production environment clean and focused only on final outputs that matter, while still allowing full validation and quarantine logic during the run.
- **Configuration:** Inference loads environment and config paths from Spark config variables (not hardcoded or widget-based), supporting flexible deployment in different workspaces.
- **Data Sources:** Inference pulls from `inference_data_pull_1`, `inference_data_pull_2`, etc., which may include additional sources (like `inference_data_pull_4`) not present in training. Table and column names may differ from the training pipeline.
- **Validation Rules:** Validation and quarantine logic are still applied, but rules may differ or be empty for some sources, and all outputs are temporary.

So your hands-on will be:
1. Find and  `data_scr.ipynb` under `src/inference/data_scoring`, the reuseble function and config already integrated
2. fill in code in cell where you see ........... show above, there are 3  places need you to modify 
3. Run the notebooks in order and validate outputs.
4. The reference solution can be find in https://dev.azure.com/ClevelandClinic/EA-Analytics/_git/eda_cdc_diab_health_ml_databricks  Azure devOps or  https://adb-8327051358258325.5.azuredatabricks.net/browse/folders/517363279983753?o=8327051358258325  in databricks, the directory is: `/Workspace/eda_project/eda_cdc_diab_health_ml_databricks/files/src/inference/data_scoring/data_scr.ipynb`, so you can reference from it step by step to see what is the difference.





