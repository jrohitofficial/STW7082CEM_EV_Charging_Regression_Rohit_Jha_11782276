# STW7082CEM - EV Charging Demand Forecasting (Rohit Jha, 11782276)

## Folder Structure
- `01_Code_PySpark/` - Runnable Jupyter Notebook (`.ipynb`), synchronized `run_pipeline.py`, and `requirements.txt`
- `02_Documentation_Submission/` - APA 7 Report (`Rohit_Jha_11782276.docx` & `.pdf`) and Approved Proposal
- `03_Tableau_Public_Direct_Import/` - Direct-import Tableau workbook (`.twb`), all 12 PySpark-exported CSVs (`tableau_exports/`), and 15-chart build guide
- `04_Output_Figures/` - All 21 generated figures (execution logs, 15 analytical charts, and executive dashboard)
- `05_Execution_Logs_and_Benchmark/` - Actual PySpark execution log, JSON audit, and CSV benchmark tables

## How to Run Locally or on Google Colab
1. **Local Execution:** Place `Charging_Data.csv` in this folder and run `jupyter notebook STW7082CEM_EV_Charging_Regression_Rohit_Jha_11782276.ipynb` (or `python3 run_pipeline.py`).
2. **Google Colab:** Upload the `.ipynb` to Colab; Cell 1 automatically mounts Google Drive and reads `/content/drive/MyDrive/bigdataassignment kaggle data/Charging_Data.csv`.
3. **Tableau Public Direct Import:** Open `03_Tableau_Public_Direct_Import/STW7082CEM_EV_Charging_Tableau_Workbook.twb` in Tableau Public Desktop (keep `tableau_exports/` in the same folder).
