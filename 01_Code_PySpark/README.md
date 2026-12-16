# `01_Code_PySpark` — Running PySpark & Jupyter Locally

## Quick Start (Local Machine / `localhost`)

1. **Prerequisites:** OpenJDK 17 (`java -version` / `JAVA_HOME`) and Python 3.11+. Place `Charging_Data.csv` in `../08_Kaggle_Dataset/Charging_Data.csv` (or set `$env:CHARGING_CSV_PATH`).
2. **Install into `.venv`:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. **Run the Notebook (`.ipynb`) on `localhost:8888`:**
   ```powershell
   python -m ipykernel install --user --name ev-pyspark --display-name "Python 3.11 (PySpark 3.5.3)"
   python -m jupyter lab STW7082CEM_EV_Charging_Regression_Rohit_Jha_11782276.ipynb
   ```
   Open the **Spark Web UI** at **`http://localhost:4040`** while Cells 2–10 are running (before Cell 11 executes `spark.stop()`).
4. **Run Headless (`run_pipeline.py`) on `local[*]` or `spark://localhost:7077`:**
   ```powershell
   # Multi-core localhost execution (default)
   .\.venv\Scripts\python.exe run_pipeline.py

   # Optional 2-Worker Spark Standalone cluster mode
   $env:SPARK_SCALA_VERSION = "2.12"
   $env:SPARK_MASTER = "spark://localhost:7077"
   .\.venv\Scripts\python.exe run_pipeline.py
   ```
5. **Google Colab Option:** Upload `STW7082CEM_EV_Charging_Regression_Rohit_Jha_11782276.ipynb` to Colab; Cell 1 auto-installs `pyspark==3.5.3`, mounts Google Drive, and proxies the Spark Web UI automatically.
6. **Tableau Public Direct Import:** Open `../03_Tableau_Public_Direct_Import/STW7082CEM_EV_Charging_Tableau_Workbook.twb` in Tableau Public Desktop (`2026.3+`).
