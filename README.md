# STW7082CEM: EV Charging Demand Forecasting (Apache Spark & Tableau Public)

**Author:** Rohit Jha (CUID: `11782276`)  
**Module:** STW7082CEM — Big Data Management and Data Visualisation  
**Stack:** Apache Spark `3.5.3` (`PySpark MLlib`), OpenJDK `17`, Python `3.11.9`, Jupyter, Tableau Public `2026.3`

---

## Repository Structure

- `01_Code_PySpark/` — Interactive notebook (`STW7082CEM_EV_Charging_Regression_Rohit_Jha_11782276.ipynb`), CLI runner (`run_pipeline.py`), `requirements.txt`, and run instructions
- `02_Documentation_Submission/` — Final APA 7 report (`Rohit_Jha_11782276.docx` & `.pdf`) and coursework proposal (`STW7082CEM_Proposal_Rohit_Jha_11782276.docx` & `.pdf`)
- `03_Tableau_Public_Direct_Import/` — Pre-wired workbook (`STW7082CEM_EV_Charging_Tableau_Workbook.twb` with 3 dashboards & 15 views `V01`–`V15`), 12 PySpark-exported CSVs (`tableau_exports/`), and 12 `.hyper` extracts (`tableau_extracts/`)
- `04_Output_Figures/` — All 24 report figures (`fig00_system_architecture.png` to `fig23_ml_regression_diagnostics_dashboard.png`)
- `05_Execution_Logs_and_Benchmark/` — Verified execution log, `data_quality_audit.json`, `model_comparison_metrics.csv`, `feature_importance.csv`, and `station_error_diagnostics.csv`
- `06_References_Paper/` — Peer-reviewed dataset paper (*Scientific Data*)
- `07_Coursework_Requirements & Sample_Provided/` — Module brief and reference samples

---

## 1. Prerequisites

1. **Java (OpenJDK 17):** Required by Apache Spark `3.5.3`. Verify with:
   ```powershell
   java -version
   ```
   Ensure `JAVA_HOME` points to your JDK 17 installation (tested with Eclipse Adoptium OpenJDK `17.0.21`).
2. **Python 3.11+:** Recommended Python `3.11.9` (`pyspark==3.5.3`).
3. **Dataset (`Charging_Data.csv`):** Excluded from Git due to file size. Download it from either official source:
   - Kaggle: `https://www.kaggle.com/datasets/muhammadwaqarvirgo/ev-charging-dataset-with-multidimensional-features`
   - Figshare: `https://doi.org/10.6084/m9.figshare.28182251.v3`

   Place the extracted `Charging_Data.csv` inside `08_Kaggle_Dataset/Charging_Data.csv` (the script automatically detects `08_Kaggle_Dataset/Charging_Data.csv`, `Charging_Data.csv`, or custom `CHARGING_CSV_PATH`).

---

## 2. Environment Setup

### Windows (PowerShell)
```powershell
cd 01_Code_PySpark
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### macOS / Linux
```bash
cd 01_Code_PySpark
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(If running on Windows outside `01_Code_PySpark/`, call `01_Code_PySpark\.venv\Scripts\python.exe` directly.)*

---

## 3. Running `.ipynb` Locally in Jupyter (`localhost:8888`)

1. Activate the virtual environment inside `01_Code_PySpark/` (from Step 2) and register or launch Jupyter with the same `.venv`:
   ```powershell
   python -m ipykernel install --user --name ev-pyspark --display-name "Python 3.11 (PySpark 3.5.3)"
   python -m jupyter lab STW7082CEM_EV_Charging_Regression_Rohit_Jha_11782276.ipynb
   ```
   *(Or for classic Notebook: `python -m jupyter notebook STW7082CEM_EV_Charging_Regression_Rohit_Jha_11782276.ipynb`.)*
2. Jupyter opens in your browser on `http://localhost:8888`.
3. Select the **`Python 3.11 (PySpark 3.5.3)`** kernel and run **Cells 1–11** sequentially.
4. While the SparkSession is active (Cells 2–10, before Cell 11 calls `spark.stop()`), monitor live DAG stages, Executors, and SQL queries in the **Spark Web UI** at:
   - **`http://localhost:4040`**

---

## 4. Running PySpark on Localhost (`local[*]` or Spark Standalone `spark://localhost:7077`)

### Mode A: Single-Machine Multi-Core (`local[*]`, default)
Uses all local CPU cores automatically (`SPARK_MASTER=local[*]`):
```powershell
cd 01_Code_PySpark
.\.venv\Scripts\python.exe run_pipeline.py
```

### Mode B: Local Spark Standalone Cluster (`spark://localhost:7077`)
1. Start a local Spark Master & Workers (set `$env:SPARK_SCALA_VERSION = "2.12"` on Windows `pip`-installed Spark):
   ```bash
   # Linux / macOS
   $SPARK_HOME/sbin/start-master.sh
   $SPARK_HOME/sbin/start-worker.sh spark://localhost:7077 --cores 4 --memory 2G
   ```
   ```powershell
   # Windows PowerShell (Master + 2 Workers x 4 cores = 8 cores)
   $env:SPARK_SCALA_VERSION = "2.12"
   & "$env:SPARK_HOME\bin\spark-class.cmd" org.apache.spark.deploy.master.Master -h localhost -p 7077 --webui-port 8080
   & "$env:SPARK_HOME\bin\spark-class.cmd" org.apache.spark.deploy.worker.Worker spark://localhost:7077 -c 4 -m 2G --webui-port 8081
   & "$env:SPARK_HOME\bin\spark-class.cmd" org.apache.spark.deploy.worker.Worker spark://localhost:7077 -c 4 -m 2G --webui-port 8082
   ```
2. Point `SPARK_MASTER` to `spark://localhost:7077` and run either the script or Jupyter:
   ```powershell
   $env:SPARK_MASTER = "spark://localhost:7077"
   .\.venv\Scripts\python.exe run_pipeline.py
   ```
   - Spark Standalone Master UI: **`http://localhost:8080`**
   - Active Job / DAG / SQL UI: **`http://localhost:4040`**

---

## 5. Verified Outputs & Tableau Workbook

- Running the pipeline on the two-worker cluster (`spark://localhost:7077`, 8 cores) cleans `441,077` raw rows into **`386,456` valid sessions (`87.62%` retention; `7,249.79 MWh`)**, trains 5 PySpark MLlib regression models (`Random Forest Regressor`: `RMSE = 6.2694 kWh`, `MAE = 4.2922 kWh`, `R² = 0.7496`, `15.30%` RMSE reduction vs. baseline), writes 12 aggregated CSVs to `03_Tableau_Public_Direct_Import/tableau_exports/`, and updates `05_Execution_Logs_and_Benchmark/`.
- Open `03_Tableau_Public_Direct_Import/STW7082CEM_EV_Charging_Tableau_Workbook.twb` in **Tableau Public Desktop `2026.3+`** to explore all 15 visualisations (`V01`–`V15`) and all 3 dashboards (`Executive_EV_Charging_Dashboard`, `Operations_Weather_Faults_Dashboard`, `ML_Regression_Diagnostics_Dashboard`).
- **Live Tableau Public Dashboard (All 3 Dashboards via Navigation Bar):** https://public.tableau.com/views/STW7082CEM_EV_Charging_Tableau_Workbook/Executive_EV_Charging_Dashboard?:language=en-GB&publish=yes&:sid=&:redirect=auth&:display_count=n&:origin=viz_share_link
- **GitHub Repository:** https://github.com/jrohitofficial/STW7082CEM_EV_Charging_Regression_Rohit_Jha_11782276.git
