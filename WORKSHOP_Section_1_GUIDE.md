# MLOps Workshop: CDC Diabetes Health ML — Hands-On Guide for Data Scientists

---

## Section 1 Understanding the MLOps Lifecycle — Overview & Workshop Goals

This workshop walks you through the **full MLOps lifecycle** using a real project already deployed on Databricks. You will:

1. Understand the MLOps architecture and project structure
2. Make a small change to a notebook (simulating real data science work)
3. Push your change through Git → Azure DevOps CI/CD → Databricks (dev → main-> stage → prod)

**Total time:** ~2.5 hours  
**Prerequisites:** Git installed, VS Code, access to Azure DevOps repo, access to dev Databricks workspace

---

### 1.1 What Is MLOps?

MLOps (Machine Learning Operations) is the practice of applying DevOps principles to machine learning. Instead of a data scientist manually training and deploying a model, MLOps automates the entire pipeline:

```
Code Change → Git → CI/CD Pipeline → Databricks Dev → Databricks Stage → Databricks Prod
```

### 1.2 Project: CDC Diabetes Health Prediction

This project predicts diabetes risk (0 = no diabetes, 1 = pre-diabetes, 2 = diabetes) using CDC health survey data. The model is a **Spark XGBoost classifier** trained on engineered health features.

**Business flow:**
1. CDC data is pulled from Snowflake into Databricks
2. Features are engineered (BMI bands, risk scores, flags)
3. Model scores every patient daily
4. Predictions are written back to Snowflake for downstream reporting

### 1.3 Project Architecture

```
╔═════════════════════════════════════════════════════════════════╗
║                        DATA SCIENTIST                           ║
║  git checkout -b feature/my-change                              ║
║  → make changes → git commit → git push origin feature/my-change║
╚══════════════════════╦══════════════════════════════════════════╝
                       │
              ┌────────▼────────┐
              │  Azure DevOps   │
              │  Pull Request   │
              │ feature → main  │
              │ ✅ PR Approval  │   ← peer code review required 
              └────────┬────────┘
                       │ Merged
                       ▼
              ┌─────────────────┐
              │  CI/CD Pipeline │
              │ (triggers: main)│
              │  ① Build Wheel  │
              │  ② Deploy → Dev │  ← Bundle deployed from azure to databricks dev workspace
              └────────┬────────┘
                       │
                       ▼
        ╔══════════════════════════════╗
        ║   Databricks DEV Workspace   ║
        ║   catalog : cl_ds_dev        ║
        ║   schema  :                  ║
        ║    cdc_diab_health           ║  ← free development / exploration
        ║    cdc_diab_health_main      ║  ← CI/CD managed (MLOps)
        ║                              ║
        ║   → Jobs & Pipelines updated ║
        ║   → Job schedule/manual run  ║
        ║   → Model trained ✔          ║
        ║   → Validate results ✔       ║
        ║   → Model registered in UC   ║
        ║     alias: champion          ║
        ╚══════════════╦═══════════════╝
                       │  Satisfied with results?
              ┌────────▼────────┐
              │  Azure DevOps   │
              │  Pull Request   │
              │  main → stage   │
              │ ✅ PR Approval  │   ← validation gate before stage
              └────────┬────────┘
                       │ Merged
                       ▼
              ┌─────────────────┐
              │  CI/CD Pipeline │
              │(triggers: stage)│
              │   Build Wheel   │
              │   Deploy → Stage│  ← Bundle deployed from azure to databricks stage workspace
              └────────┬────────┘
                       │
                       ▼
        ╔══════════════════════════════╗
        ║  Databricks STAGE Workspace  ║
        ║  catalog : cl_ds_stage       ║
        ║  schema  : cdc_diab_health   ║
        ║                              ║
        ║  → Jobs & Pipelines updated  ║
        ║  → Job schedule/manual run   ║
        ║  → Model retrained ✔         ║
        ║  → Validate results ✔        ║
        ║  → Model registered in UC    ║
        ║     alias: staging           ║
        ╚══════════════╦═══════════════╝
                       │  ← Satisfied with result?
           ┌───────────┴────────────┐
           ▼  Merged                ▼  
  ┌────────────────┐       ┌──────────────────────┐
  │  Azure DevOps  │       │  CI/CD Pipeline      │
  │  Pull Request  │       │(triggers: stage)     │
  │  stage → prod  │       │                      │
  │ ✅ PR Approval │       │Export Model to Azure│   ← Auto weekly trigger for this project       
  └───────┬────────┘       │ ✅ Approval or auto │   ← (manual or automatic)
          │                └───────┬──────────────┘
          └───────────┬────────────┘
                      │ Merged
                      ▼
              ┌─────────────────┐
              │  CI/CD Pipeline │
              │(triggers: prod) │
              │  Build Wheel    │
              │  Deploy → Prod  │
              │(inference only) │  ← Bundle deployed  inference jobs from azure to databricks prod workspace
              └───────┬─────────┘
                      │                                                             
                      ▼ 
        ╔══════════════════════════════╗           ┌──────────────────────────────┐
        ║   Databricks PROD Workspace  ║<──────────│      CI/CD Pipeline         │
        ║   catalog : cl_ds_prod       ║           │    (triggers: prod)         │
        ║   schema  : cdc_diab_health  ║           │  Import model to Prod       │
        ║                              ║           │  ✅ Approval or Auto        │
        ║   → Inference Jobs &         ║           │  (manual or automatic)      │
        ║     Pipelines updated        ║           └──────────────────────────────┘
        ║   → Model registered in UC   ║
        ║     alias: production        ║
        ║   → Inference job uses       ║
        ║     new model                ║
        ╚══════════════════════════════╝
```

### 1.4 Repository Structure

```
eda_cdc_diab_health_ml_databricks/     #azure pipeline name changed for easier understanding 
├── .azure-pipelines/
│   ├── dev_stage_pipeline.yml         # CI/CD pipeline for dev and stage (build, test, deploy)
│   ├── prod_pipeline.yml              # CI/CD pipeline for prod (deploy inference jobs, import model)
│   ├── model_export_pipeline.yml      # Pipeline to export model from stage to Azure Artifacts
│   └── model_import_pipeline.yml      # Pipeline to import/promote model to prod
├── config/
│   └── config.json                   # Per-environment config (dev/stage/prod)
├── databricks_dev.yml                # Databricks bundle config for dev workspace
├── databricks_stage.yml              # Databricks bundle config for stage workspace
├── databricks_prod.yml               # Databricks bundle config for prod workspace
├── pyproject.toml                    # Python package definition (CDC_DIAB_HEALTH)
├── resources/
│   ├── dev/                          # Databricks job/pipeline YMLs for dev
│   ├── stage/                        # Databricks job/pipeline YMLs for stage
│   └── prod/                         # Databricks job/pipeline YMLs for prod
└── src/
    ├── components/                   # Training pipeline notebooks
    │   ├── data_ingestion/
    │   │   └── training_data_pull.ipynb       # Pulls training data from source
    │   ├── data_validation/
    │   │   └── quarantine_reason.ipynb        # Data quarantine logic/reporting
    │   ├── feature_engineering/
    │   │   └── Feature_Engineering.ipynb      # Feature engineering steps
    │   ├── model_training/
    │   │   └── model_train.ipynb              # Model training pipeline
    │   └── model_evaluation/
    │       └── model_evaluation.ipynb         # Model evaluation and metrics
    └── Inference/                            # Inference pipeline notebooks
        ├── data_scoring/
        │   ├── data_src.ipynb                 # Pulls daily scoring data (DLT)
        │   └── scoring_data_validation.ipynb  # Validates scoring data
        └── model_scoring/
            └── model_scoring.ipynb            # Scores patients, writes results to Snowflake
```


**Key Ops .yml Files & Config Files:**

- **Azure Pipeline YAML** (`.azure-pipelines/eda_cdc_health_diab_ml_databricks.yml`):
    - Defines the CI/CD pipeline in Azure DevOps.
    - Orchestrates build, test, deployment, model export, and promotion steps.
    - Triggers on branch changes (`main`, `stage`, `prod`) and manages the end-to-end automation.

- **Databricks Bundle YAMLs** (`databricks_dev.yml`, `databricks_stage.yml`, `databricks_prod.yml`):
    - Define the deployment configuration for each Databricks workspace (dev, stage, prod).
    - Specify workspace connection, bundle settings, and deployment targets.
    - Used by the Databricks CLI to deploy jobs, pipelines, and notebooks to the correct environment.

- **Resource YAMLs** (`resources/dev/`, `resources/stage/`, `resources/prod/`):
    - Contain job and pipeline definitions for Databricks (one set per environment).
    - Specify which notebooks/scripts to run, cluster settings, schedules, and dependencies.
    - Deployed by the Databricks CLI as part of the bundle, updating jobs and DLT pipelines in the workspace.

- **Config File** (`config/config.json`):
    - Stores environment settings (catalog, schema, credentials) for each environment.
    - Loaded by notebooks and jobs at runtime to pick the right config.
    - Keeps code and deployments environment-agnostic and DRY.

**Summary:**
- Azure pipeline YAML = automation workflow (CI/CD)
- Databricks bundle YAML = environment-specific deployment config
- Resource YAMLs = actual job/pipeline definitions for Databricks
- config.json = runtime environment settings for jobs/notebooks

### 1.5 Git Branching Strategy

| Branch | Purpose | Deploys to |
|--------|---------|-----------|
| `main`  | Development / integration | Databricks **Dev** workspace |
| `stage` | Pre-production validation | Databricks **Stage** workspace + triggers model export to **Azure ARTIFACTS** |
| `prod`  | Production inference only  | Databricks **Prod** workspace + runs inference jobs, imports model from **Azure ARTIFACTS**  |

### 1.6 What Happens When You Push to Git Branches

This section explains how the YAML and config files work together in the CI/CD process:

**Push to `main`:**
1. The **azure_dev_stage_pipeline.yml** triggers on `main` (code change or PR merge).
2. Builds the Python wheel (`CDC_DIAB_HEALTH-0.1.0-py3-none-any.whl`) using `pyproject.toml`.
3. Uses `databricks_dev.yml` (Databricks bundle YAML) to define what will be deployed to the dev workspace.
4. Deploys all jobs and DLT pipelines defined in `resources/dev/` (resource YAMLs) to Databricks dev.
5. Notebooks and jobs load their runtime settings (catalog, schema, credentials) from `config/config.json` for the dev environment.
6. Trains and registers the model in Unity Catalog with alias `champion`.
7. Data scientist runs and validates jobs in dev. If satisfied, creates a PR from `main` to `stage`.

**Push to `stage`:**
1. The **azure_dev_stage_pipeline.yml** triggers on `stage` (code change or PR merge).
2. Builds the Python wheel (same as above).
3. Uses `databricks_stage.yml` to define what will be deployed to the stage workspace.
4. Deploys all jobs and DLT pipelines defined in `resources/stage/` to Databricks stage.
5. Notebooks and jobs load their runtime settings from `config/config.json` for the stage environment.
6. Trains and registers the model in Unity Catalog with alias `staging`.
7. The **azure_model_export_pipeline.yml** exports the new model version from stage to Azure Artifacts for promotion.
8. If ready for production, creates a PR from `stage` to `prod`.

**Push to `prod`:**
1. The **azure_prod_pipeline.yml** triggers on `prod` either by code change (PR merge) **or** on a schedule (e.g., weekly auto-promotion).
2. Uses `databricks_prod.yml` to define what will be deployed to the prod workspace.
3. Deploys all inference jobs and DLT pipelines defined in `resources/prod/` to Databricks prod.
4. Notebooks and jobs load their runtime settings from `config/config.json` for the prod environment.
5. The **azure_model_import_pipeline.yml** imports the latest model from Azure Artifacts/MLflow and registers it in Unity Catalog with alias `production`.
6. Inference jobs in prod now use the new model version.

> **Note:**
> - The YAML files (`databricks_*.yml` and resource YAMLs) control what gets deployed and where.
> - `config.json` provides the actual runtime values for each environment, keeping code and deployments DRY and environment-agnostic.
> - If no code changes are made, the scheduled prod pipeline will still retrain the model in stage, export the latest model, and promote it to prod automatically. This ensures the production model stays up to date with the latest data, even without code changes.


### 1.7 Your Hands-On Task

You are a data scientist tasked with updating the project. For this exercise, you will modify the **feature selection rules** in the training data. For example, you might change the line `"valid_Age": "(Age BETWEEN 7 AND 13)",` to any age range you prefer in `src/components/data_ingestion/training_data_pull.ipynb`. After making your change, you will push the updated code to the Azure DevOps repository to trigger the automated CI/CD process and deploy your update through the pipeline.

**Step-by-Step Guidance:**

1. **Create your own branch in Azure repo**
    Go to Azure devOps repo: https://dev.azure.com/ClevelandClinic/EA-Analytics/_git/eda_cdc_diab_health_ml_databricks, create your own new branch based on dev branch

2. **Git Clone the project repo to your local vs code**

     Go to Azure devOps repo:` https://dev.azure.com/ClevelandClinic/EA-Analytics/_git/eda_cdc_diab_health_ml_databricks `, 
    navigate to clone botton at uper right, directly click on Clone in VS Code 
    or type: 
        ` git clone https://ClevelandClinic@dev.azure.com/ClevelandClinic/EA-Analytics/_git/eda_cdc_diab_health_ml_databricks  `
    in your local VS Code terminal 

    now the project is cloned to your local and ready to use, 
    
    > **Note:**
    > - Make sure you goes to your own branch in VS Code, all local modification happens to your own branch

    to verify your connection, `git pull` to test if your code is up to date with remote and git 
                               `git status` to check your current branch and remote 

3. **Open the Training Data Pull Notebook**
    - In VS Code, navigate to `src/components/data_ingestion/training_data_pull.ipynb`.

4. **Locate the Feature Selection Rule**
    - Find the line that defines the `valid_Age` rule in last cell:
      ```python
      "valid_Age": "(Age BETWEEN 7 AND 13)",
      ```

5. **Edit the Rule**
    - Change the age range to your desired values from (1-13), for example:
      ```python
      "valid_Age": "(Age BETWEEN 5 AND 13)", 
      ```

    > **Note:**
    > - You can freely change any feature rule, but make sure to only modify rules in this data pull notebook. Since multiple people work on this project, avoid changes that could cause schema mismatches or conflicts—changing rules is safe, as it only affects raw data filtering.
    > 
    > - Data set reference: [CDC Diabetes Health Indicators](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators)

6. **Save the Notebook**
    - Make sure to save your changes in VS Code.

7. **Commit Your Change**
    go to VS Code source control(Ctrl+Shift=G), click "+" to stage the changes and commit it 
    or alternatively you can:
    - Open a terminal in the project root directory.
    - Stage your change:
      ```bash
      git add src/components/data_ingestion/training_data_pull.ipynb
      ```
    - Commit with a descriptive message:
      ```bash
      git commit -m "feat: update valid_Age selection rule in training_data_pull.ipynb"
      ```

8. **Push to Azure DevOps**
    Multiple ways , directly syn from source control or click push botton or:
    - Push your branch to the remote repository:
      ```bash
      git push origin <your-feature-branch>
      ```
    Now your code update is shown in your own branch in Azure repo

9. **Create a Pull Request to Dev**
    - In Azure DevOps, open a new pull request from your feature branch to `Dev`. and request someone to approve to `Dev`. Stop here!!!!! .`Dev` will be merge to `Main` later, please hold on here, do NOT push to `Dev` and `Main` because multiple people is working at same time, so only the solution change will push to `Dev` and later to `Main` in case of unforseen accident happens. and everyone can watch and follow the process together
    - Add a clear title and description, then assign a reviewer.

10. **Complete the Pull Request**
    - Once approved, complete and merge the PR. This will trigger the CI/CD pipeline.

11. **Monitor the Pipeline**
    - Go to Azure DevOps → Navigate to Pipelines and watch the pipeline run. Your change will be deployed through the automated process.
    pipeline link: https://dev.azure.com/ClevelandClinic/EA-Analytics/_build?definitionId=1982

12. **Run Updated job in Databricks**

    - Go to Databricks dev workspace. Navigate project bundle path: `/Workspace/eda_project/eda_cdc_diab_health_ml_databricks` you will see the code updated there, check and see the update.
    - Then go to Job and Pipeline UI, you will find your job for this project anything job or pipeline include `cdc_diab_health` and run as `SP_cdc_diab_health_main` belongs to this project in dev workspace.
    - Run the job, check the out put, make sure everything is as desired

12.  **Create Pull Request to Stage**
    - Once everything in main is as desired, go back to Azure devops repeate the pull request similar to make a PR to merge changes to main, this time Merge changes from main to stage, and think of what's the next step! 
    - After stage jobs fully done, then start the PR in Azure, this time merge stage to prod, and think of what's the next steps!


     **Hint:**
     Check **Section 1.6: What Happens When You Push to Git Branches** to see the workflow you can follow.

