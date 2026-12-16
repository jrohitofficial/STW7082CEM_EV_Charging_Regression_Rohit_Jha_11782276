# --- Cell 2 ---
import getpass
import json
import os
import platform
import re
import socket
import sys
import time
from datetime import datetime

IS_COLAB = "google.colab" in sys.modules

print("=" * 65)
print("EXECUTION ENVIRONMENT & DEVICE VERIFICATION")
print("=" * 65)
print(f"Student / User : {getpass.getuser()}")
print(f"Device / Host  : {socket.gethostname()}")
print(f"OS Platform    : {platform.platform()}")
print(f"Python Version : {sys.version.split()[0]}")
print(f"CPU Cores      : {os.cpu_count()}")
print(f"Execution Mode : {'Google Colab' if IS_COLAB else 'Local Machine'}")
print(f"Run Timestamp  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 65)

LOCAL_CSV_PATH = os.environ.get("CHARGING_CSV_PATH", "")

if IS_COLAB:
    import subprocess
    try:
        import pyspark
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pyspark==3.5.3"])
    from google.colab import drive
    drive.mount("/content/drive")
    DATA_PATH = "/content/drive/MyDrive/bigdataassignment kaggle data/Charging_Data.csv"
    EXPORT_DIR = "/content/drive/MyDrive/bigdataassignment kaggle data/tableau_exports"
    BENCH_DIR = "/content/drive/MyDrive/bigdataassignment kaggle data/benchmark_outputs"
else:
    candidates = [
        LOCAL_CSV_PATH,
        "Charging_Data.csv",
        os.path.join("data", "Charging_Data.csv"),
        os.path.join("..", "08_Kaggle_Dataset", "Charging_Data.csv"),
        os.path.join("08_Kaggle_Dataset", "Charging_Data.csv"),
        os.path.join("..", "09_Dataset", "Charging_Data.csv"),
        os.path.join("09_Dataset", "Charging_Data.csv"),
        os.path.expanduser("~/Downloads/Charging_Data.csv"),
        os.path.expanduser("~/Desktop/Charging_Data.csv"),
    ]
    DATA_PATH = next((p for p in candidates if p and os.path.exists(p)), "Charging_Data.csv")
    default_export = next(
        (os.path.abspath(p) for p in [os.path.join("..", "03_Tableau_Public_Direct_Import", "tableau_exports"), os.path.join("03_Tableau_Public_Direct_Import", "tableau_exports")] if os.path.exists(os.path.dirname(p))),
        os.path.abspath("tableau_exports"),
    )
    default_bench = next(
        (os.path.abspath(p) for p in [os.path.join("..", "05_Execution_Logs_and_Benchmark"), "05_Execution_Logs_and_Benchmark"] if os.path.exists(p)),
        os.path.abspath("benchmark_outputs"),
    )
    EXPORT_DIR = os.environ.get("TABLEAU_EXPORT_DIR", default_export)
    BENCH_DIR = os.environ.get("BENCHMARK_DIR", default_bench)

os.makedirs(EXPORT_DIR, exist_ok=True)
os.makedirs(BENCH_DIR, exist_ok=True)
print(f"Dataset Path   : {DATA_PATH}")
print(f"File Exists    : {os.path.exists(DATA_PATH)}")
print(f"Tableau Exports: {EXPORT_DIR}")

# --- Cell 4 ---
from pyspark import StorageLevel
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType

# Supports both Spark Standalone multi-worker ("spark://localhost:7077") and local multi-core ("local[*]")
SPARK_MASTER = os.environ.get("SPARK_MASTER", "local[*]")
os.environ.setdefault("SPARK_SCALA_VERSION", "2.12")
if "PYSPARK_PYTHON" not in os.environ:
    os.environ["PYSPARK_PYTHON"] = sys.executable

builder = (
    SparkSession.builder
    .appName("STW7082CEM_EV_Charging_Regression_Rohit_Jha_11782276")
    .master(SPARK_MASTER)
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "16")
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
    .config("spark.hadoop.dfs.replication", "2")
    .config("spark.ui.enabled", "true")
)
if SPARK_MASTER.startswith("spark://"):
    builder = (
        builder
        .config("spark.driver.host", "localhost")
        .config("spark.driver.extraJavaOptions", "-Djava.net.preferIPv4Stack=true")
        .config("spark.executor.extraJavaOptions", "-Djava.net.preferIPv4Stack=true")
        .config("spark.executor.cores", "4")
        .config("spark.executor.memory", "1536m")
        .config("spark.cores.max", "8")
        .config("spark.executorEnv.SPARK_SCALA_VERSION", "2.12")
        .config("spark.executorEnv.PYSPARK_PYTHON", sys.executable)
    )
spark = builder.getOrCreate()
spark.sparkContext.setLogLevel("WARN")

print(f"Spark Version       : {spark.version}")
print(f"Spark Master        : {spark.sparkContext.master}")
print(f"Application ID      : {spark.sparkContext.applicationId}")
print(f"Default Parallelism : {spark.sparkContext.defaultParallelism}")
print(f"HDFS Replication    : {spark.conf.get('spark.hadoop.dfs.replication')}")
print(f"Spark Web UI URL    : {spark.sparkContext.uiWebUrl} (localhost:4040)")
if IS_COLAB:
    from google.colab.output import eval_js
    ui_port = int(spark.sparkContext.uiWebUrl.split(":")[-1])
    print(f"Colab Spark Web UI  : {eval_js(f'google.colab.kernel.proxyPort({ui_port})')}")

# --- Cell 6 ---
raw_df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .option("encoding", "ISO-8859-1")
    .csv(DATA_PATH)
)

orig_cols = raw_df.columns
raw_count = raw_df.count()
dtype_set = {dtype for _, dtype in raw_df.dtypes}

print(f"Original Row Count    : {raw_count:,} (Requirement >= 500)")
print(f"Original Column Count : {len(orig_cols)} (Requirement >= 10)")
print(f"Distinct Data Types   : {len(dtype_set)} -> {sorted(dtype_set)} (Requirement >= 3)")
raw_df.printSchema()
raw_df.show(5, truncate=False)

# --- Cell 8 ---
def map_column(name):
    low = re.sub(r"[^0-9a-zA-Z]+", "_", name.strip()).strip("_").lower()
    if low in ("userid", "user_id"):
        return "User_ID"
    if low == "charging_post_id":
        return "Charging_Post_ID"
    if low == "location_information":
        return "Location_Information"
    if low == "district_name":
        return "District_Name"
    if low == "order_creation_time":
        return "Order_Creation_Time"
    if low.startswith("transaction_power"):
        return "Transaction_Power_kWh"
    if low.startswith("electricity_cost"):
        return "Electricity_Cost_Yuan"
    if low.startswith("service_charge"):
        return "Service_Charge_Yuan"
    if low.startswith("transaction_amount"):
        return "Transaction_Amount_Yuan"
    if low.startswith("actual_payment"):
        return "Actual_Payment_Yuan"
    if low == "start_time":
        return "Start_Time"
    if low == "end_time":
        return "End_Time"
    if low == "payment_time":
        return "Payment_Time"
    if low.startswith("temperature"):
        return "Temperature_C"
    if low.startswith("relative_humidity"):
        return "Relative_Humidity_Pct"
    if low.startswith("precipitation"):
        return "Precipitation_mm"
    if low == "end_cause":
        return "End_Cause"
    if low == "is_full_charge":
        return "Is_full_charge"
    if low == "is_user_stop":
        return "Is_user_stop"
    if low == "is_nonsystem_fault":
        return "Is_nonsystem_fault"
    if low == "is_system_issue":
        return "Is_system_issue"
    if low == "is_ev_fault":
        return "Is_EV_fault"
    if low == "is_other_fault":
        return "Is_other_fault"
    if low == "is_abnormal":
        return "Is_abnormal"
    return name

df = raw_df
for c in orig_cols:
    new_name = map_column(c)
    if new_name != c:
        df = df.withColumnRenamed(c, new_name)

print("Standardised Columns:", df.columns)

null_row = df.select([F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c) for c in df.columns]).collect()[0].asDict()
print("Missing Values Per Column (Before Cleaning):", {k: v for k, v in null_row.items() if v > 0} or "None (0 nulls)")

ts_cols = ["Order_Creation_Time", "Start_Time", "End_Time", "Payment_Time"]
for c in ts_cols:
    if c in df.columns:
        df = df.withColumn(c, F.to_timestamp(F.trim(F.regexp_replace(F.col(c).cast("string"), r"[\t\r\n]+", ""))))

for sc in ["Location_Information", "District_Name", "End_Cause"]:
    if sc in df.columns:
        df = df.withColumn(sc, F.trim(F.regexp_replace(F.col(sc).cast("string"), r"[\t\r\n]+", "")))

num_cols = [
    "Transaction_Power_kWh", "Electricity_Cost_Yuan", "Service_Charge_Yuan",
    "Transaction_Amount_Yuan", "Actual_Payment_Yuan",
    "Temperature_C", "Relative_Humidity_Pct", "Precipitation_mm"
]
for c in num_cols:
    if c in df.columns:
        df = df.withColumn(c, F.col(c).cast(DoubleType()))

flag_cols = [
    "Is_full_charge", "Is_user_stop", "Is_nonsystem_fault",
    "Is_system_issue", "Is_EV_fault", "Is_other_fault", "Is_abnormal"
]
for c in flag_cols:
    if c in df.columns:
        df = df.withColumn(
            c,
            F.when(F.lower(F.trim(F.col(c).cast("string"))).isin("true", "1", "yes"), 1)
             .otherwise(0)
             .cast(IntegerType())
        )

clean_df = (
    df.dropDuplicates()
    .na.drop(subset=[
        "Transaction_Power_kWh", "Start_Time", "End_Time",
        "Location_Information", "Charging_Post_ID", "User_ID"
    ])
    .filter(F.col("Transaction_Power_kWh") > 0)
    .withColumn(
        "session_duration_min",
        (F.unix_timestamp("End_Time") - F.unix_timestamp("Start_Time")) / 60.0
    )
    .filter((F.col("session_duration_min") > 0) & (F.col("session_duration_min") <= 1440))
    .withColumn(
        "queue_wait_min",
        F.greatest(
            F.lit(0.0),
            (F.unix_timestamp("Start_Time") - F.unix_timestamp("Order_Creation_Time")) / 60.0
        )
    )
    .withColumn("start_hour", F.hour("Start_Time"))
    .withColumn("hour_sin", F.sin(2.0 * 3.141592653589793 * F.col("start_hour") / 24.0))
    .withColumn("hour_cos", F.cos(2.0 * 3.141592653589793 * F.col("start_hour") / 24.0))
    .withColumn("day_of_week", F.dayofweek("Start_Time"))
    .withColumn("month", F.month("Start_Time"))
    .withColumn("year", F.year("Start_Time"))
    .withColumn("is_weekend", F.when(F.col("day_of_week").isin(1, 7), 1).otherwise(0))
    .withColumn(
        "tou_period",
        F.when(F.col("start_hour").isin(19, 20), "Sharp")
         .when(F.col("start_hour").isin(8, 9, 10, 13, 14, 15, 16, 17, 18, 21), "Peak")
         .otherwise("Off-Peak")
    )
    .withColumn("log_duration", F.log1p(F.col("session_duration_min")))
    .withColumn("duration_x_full", F.col("session_duration_min") * F.col("Is_full_charge").cast(DoubleType()))
    .persist(StorageLevel.MEMORY_AND_DISK)
)

clean_count = clean_df.count()
retention_pct = round(clean_count / raw_count * 100, 2)
print(f"Cleaned Row Count      : {clean_count:,}")
print(f"Rows Retained          : {retention_pct:.2f}%")
print(f"Original Columns Kept  : {len(orig_cols)} / {len(orig_cols)} (100.0% in EDA)")

# --- Cell 10 ---
print("Target & Meteorological Summary Statistics:")
summary_df = clean_df.select(
    "Transaction_Power_kWh", "session_duration_min", "queue_wait_min",
    "Temperature_C", "Relative_Humidity_Pct", "Precipitation_mm"
).summary("count", "mean", "stddev", "min", "25%", "50%", "75%", "max")
summary_df.show(truncate=False)

clean_df.createOrReplaceTempView("ev_charging")

print("Spark SQL: Demand by Time-of-Use (TOU) Tariff Period:")
tou_summary = spark.sql('''
    SELECT
        tou_period,
        COUNT(*) AS sessions,
        ROUND(SUM(Transaction_Power_kWh), 2) AS total_kwh,
        ROUND(AVG(Transaction_Power_kWh), 2) AS avg_kwh,
        ROUND(AVG(session_duration_min), 2) AS avg_duration_min
    FROM ev_charging
    GROUP BY tou_period
    ORDER BY sessions DESC
''')
tou_summary.show(truncate=False)

print("Spark SQL: Demand by District & Station:")
station_summary = spark.sql('''
    SELECT
        Location_Information,
        District_Name,
        COUNT(*) AS sessions,
        ROUND(SUM(Transaction_Power_kWh), 2) AS total_kwh,
        ROUND(AVG(Transaction_Power_kWh), 2) AS avg_kwh,
        ROUND(AVG(Is_abnormal) * 100, 2) AS abnormal_pct
    FROM ev_charging
    GROUP BY Location_Information, District_Name
    ORDER BY total_kwh DESC
''')
station_summary.show(20, truncate=False)

corr_cols = [
    "session_duration_min", "queue_wait_min", "Temperature_C",
    "Relative_Humidity_Pct", "Precipitation_mm", "start_hour",
    "hour_sin", "hour_cos", "is_weekend", "Is_full_charge", "Is_abnormal"
]
correlations = {}
print("Pearson Correlation with Transaction_Power_kWh:")
for c in corr_cols:
    val = round(clean_df.stat.corr("Transaction_Power_kWh", c), 4)
    correlations[c] = val
    print(f"  {c:<24s}: {val:+.4f}")

# --- Cell 12 ---
leakage_cols = [
    "Electricity_Cost_Yuan",
    "Service_Charge_Yuan",
    "Transaction_Amount_Yuan",
    "Actual_Payment_Yuan",
]

retained_count = len(orig_cols) - len(leakage_cols)
print(f"Original Columns Retained for Modelling: {retained_count} / {len(orig_cols)} ({retained_count/len(orig_cols)*100:.1f}% >= 80%)")
print(f"Excluded Post-Session Leakage Columns  : {leakage_cols}")

model_df = clean_df.drop(*[c for c in leakage_cols if c in clean_df.columns])

# Strictly split 80:20 BEFORE computing any historical profiles or fitting any transformers
train_raw, test_raw = model_df.randomSplit([0.8, 0.2], seed=42)
train_raw = train_raw.persist(StorageLevel.MEMORY_AND_DISK)
test_raw = test_raw.persist(StorageLevel.MEMORY_AND_DISK)

train_count = train_raw.count()
test_count = test_raw.count()
print(f"Training Set (80%): {train_count:,} rows")
print(f"Testing Set  (20%): {test_count:,} rows")

# Compute global train-only priors for Empirical Bayes smoothing (zero test leakage)
gstats = train_raw.agg(
    F.avg("Transaction_Power_kWh").alias("g_kwh"),
    F.avg(F.col("Transaction_Power_kWh") / F.col("session_duration_min")).alias("g_rate"),
).collect()[0]
G_KWH, G_RATE = float(gstats["g_kwh"]), float(gstats["g_rate"])

M_POST, M_USER = 10.0, 5.0
post_agg = train_raw.groupBy("Charging_Post_ID").agg(
    F.count("*").alias("p_cnt"),
    F.sum("Transaction_Power_kWh").alias("p_sum_kwh"),
    F.sum(F.col("Transaction_Power_kWh") / F.col("session_duration_min")).alias("p_sum_rate"),
)
user_agg = train_raw.groupBy("User_ID").agg(
    F.count("*").alias("u_cnt"),
    F.sum("Transaction_Power_kWh").alias("u_sum_kwh"),
    F.sum(F.col("Transaction_Power_kWh") / F.col("session_duration_min")).alias("u_sum_rate"),
)

def attach_historical_profiles(df_in, is_train=False):
    j = df_in.join(F.broadcast(post_agg), on="Charging_Post_ID", how="left").join(user_agg, on="User_ID", how="left")
    if is_train:
        cur_rate = F.col("Transaction_Power_kWh") / F.col("session_duration_min")
        j = (
            j.withColumn("post_avg_kwh", (F.col("p_sum_kwh") - F.col("Transaction_Power_kWh") + M_POST * G_KWH) / (F.col("p_cnt") - 1.0 + M_POST))
             .withColumn("post_avg_rate", (F.col("p_sum_rate") - cur_rate + M_POST * G_RATE) / (F.col("p_cnt") - 1.0 + M_POST))
             .withColumn("user_avg_kwh", (F.col("u_sum_kwh") - F.col("Transaction_Power_kWh") + M_USER * G_KWH) / (F.col("u_cnt") - 1.0 + M_USER))
             .withColumn("user_avg_rate", (F.col("u_sum_rate") - cur_rate + M_USER * G_RATE) / (F.col("u_cnt") - 1.0 + M_USER))
        )
    else:
        j = (
            j.withColumn("post_avg_kwh", (F.coalesce(F.col("p_sum_kwh"), F.lit(0.0)) + M_POST * G_KWH) / (F.coalesce(F.col("p_cnt"), F.lit(0.0)) + M_POST))
             .withColumn("post_avg_rate", (F.coalesce(F.col("p_sum_rate"), F.lit(0.0)) + M_POST * G_RATE) / (F.coalesce(F.col("p_cnt"), F.lit(0.0)) + M_POST))
             .withColumn("user_avg_kwh", (F.coalesce(F.col("u_sum_kwh"), F.lit(0.0)) + M_USER * G_KWH) / (F.coalesce(F.col("u_cnt"), F.lit(0.0)) + M_USER))
             .withColumn("user_avg_rate", (F.coalesce(F.col("u_sum_rate"), F.lit(0.0)) + M_USER * G_RATE) / (F.coalesce(F.col("u_cnt"), F.lit(0.0)) + M_USER))
        )
    return (
        j.withColumn("expected_kwh_post", F.col("session_duration_min") * F.col("post_avg_rate"))
         .withColumn("expected_kwh_user", F.col("session_duration_min") * F.col("user_avg_rate"))
         .drop("p_cnt", "p_sum_kwh", "p_sum_rate", "u_cnt", "u_sum_kwh", "u_sum_rate")
    )

train_df = attach_historical_profiles(train_raw, is_train=True).persist(StorageLevel.MEMORY_AND_DISK)
test_df = attach_historical_profiles(test_raw, is_train=False).persist(StorageLevel.MEMORY_AND_DISK)
print("Attached leakage-free leave-one-out post and user power-rate profiles strictly from training split.")

# --- Cell 14 ---
from pyspark.ml import Pipeline
from pyspark.ml.feature import Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler

cat_cols = ["Location_Information", "District_Name", "tou_period"]
impute_cols = ["Temperature_C", "Relative_Humidity_Pct", "Precipitation_mm", "queue_wait_min"]
imputed_out = [f"{c}_imp" for c in impute_cols]
direct_num_cols = [
    "session_duration_min", "log_duration", "duration_x_full",
    "post_avg_kwh", "post_avg_rate", "user_avg_kwh", "user_avg_rate",
    "expected_kwh_post", "expected_kwh_user",
    "start_hour", "hour_sin", "hour_cos",
    "day_of_week", "month", "year", "is_weekend",
    "Is_full_charge", "Is_user_stop", "Is_nonsystem_fault",
    "Is_system_issue", "Is_EV_fault", "Is_other_fault", "Is_abnormal"
]

for nc in direct_num_cols + impute_cols:
    train_df = train_df.withColumn(nc, F.col(nc).cast(DoubleType()))
    test_df = test_df.withColumn(nc, F.col(nc).cast(DoubleType()))

indexers = [
    StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
    for c in cat_cols
]
encoder = OneHotEncoder(
    inputCols=[f"{c}_idx" for c in cat_cols],
    outputCols=[f"{c}_ohe" for c in cat_cols],
    handleInvalid="keep",
)
imputer = Imputer(strategy="median", inputCols=impute_cols, outputCols=imputed_out)

feature_inputs = direct_num_cols + imputed_out + [f"{c}_ohe" for c in cat_cols]
assembler = VectorAssembler(inputCols=feature_inputs, outputCol="raw_features", handleInvalid="skip")
scaler = StandardScaler(inputCol="raw_features", outputCol="features", withMean=False, withStd=True)

prep_pipeline = Pipeline(stages=indexers + [encoder, imputer, assembler, scaler])
prep_model = prep_pipeline.fit(train_df)

train_prepared = prep_model.transform(train_df).select(
    "features",
    F.col("Transaction_Power_kWh").alias("label"),
    "Location_Information",
    "District_Name",
    "tou_period",
    "Start_Time",
).persist(StorageLevel.MEMORY_AND_DISK)

test_prepared = prep_model.transform(test_df).select(
    "features",
    F.col("Transaction_Power_kWh").alias("label"),
    "Location_Information",
    "District_Name",
    "tou_period",
    "Start_Time",
).persist(StorageLevel.MEMORY_AND_DISK)

print(f"Prepared Train Rows: {train_prepared.count():,}")
print(f"Prepared Test Rows : {test_prepared.count():,}")

# --- Cell 16 ---
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.regression import (
    DecisionTreeRegressor,
    GBTRegressor,
    GeneralizedLinearRegression,
    LinearRegression,
    RandomForestRegressor,
)
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder, TrainValidationSplit

eval_rmse = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse")
eval_mae = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="mae")
eval_r2 = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="r2")

results = []
fitted_models = {}
test_predictions = {}

def run_and_log(name, role, estimator, param_grid=None, use_tvs=False):
    t0 = time.time()
    if param_grid is not None and use_tvs:
        tuner = TrainValidationSplit(
            estimator=estimator,
            estimatorParamMaps=param_grid,
            evaluator=eval_rmse,
            trainRatio=0.8,
            seed=42,
        )
        model = tuner.fit(train_prepared).bestModel
    elif param_grid is not None:
        tuner = CrossValidator(
            estimator=estimator,
            estimatorParamMaps=param_grid,
            evaluator=eval_rmse,
            numFolds=3,
            seed=42,
        )
        model = tuner.fit(train_prepared).bestModel
    else:
        model = estimator.fit(train_prepared)
    elapsed = time.time() - t0

    preds = model.transform(test_prepared)
    rmse = eval_rmse.evaluate(preds)
    mae = eval_mae.evaluate(preds)
    r2 = eval_r2.evaluate(preds)

    fitted_models[name] = model
    test_predictions[name] = preds
    results.append({
        "Model": name,
        "Role": role,
        "RMSE_kWh": round(rmse, 4),
        "MAE_kWh": round(mae, 4),
        "R2": round(r2, 4),
        "Train_Time_Sec": round(elapsed, 2),
    })
    print(f"{name:<32s} | RMSE={rmse:.4f} | MAE={mae:.4f} | R2={r2:.4f} | Time={elapsed:.1f}s")

lr = LinearRegression(featuresCol="features", labelCol="label", maxIter=100)
lr_grid = ParamGridBuilder().addGrid(lr.regParam, [0.0, 0.1]).build()
run_and_log("Linear Regression", "Baseline", lr, lr_grid)

glr = GeneralizedLinearRegression(
    featuresCol="features", labelCol="label", family="gaussian", link="identity", maxIter=50
)
glr_grid = ParamGridBuilder().addGrid(glr.regParam, [0.01, 0.1]).build()
run_and_log("Generalized Linear Regression", "Comparison 1", glr, glr_grid)

dt = DecisionTreeRegressor(featuresCol="features", labelCol="label", seed=42)
dt_grid = ParamGridBuilder().addGrid(dt.maxDepth, [6, 10]).build()
run_and_log("Decision Tree Regressor", "Comparison 2", dt, dt_grid)

rf = RandomForestRegressor(featuresCol="features", labelCol="label", numTrees=25, seed=42)
rf_grid = ParamGridBuilder().addGrid(rf.maxDepth, [8, 10]).build()
run_and_log("Random Forest Regressor", "Comparison 3", rf, rf_grid, use_tvs=True)

gbt = GBTRegressor(featuresCol="features", labelCol="label", maxDepth=6, stepSize=0.08, seed=42)
gbt_grid = ParamGridBuilder().addGrid(gbt.maxIter, [25, 40]).build()
run_and_log("Gradient-Boosted Trees (GBT)", "Comparison 4", gbt, gbt_grid, use_tvs=True)

results_df = spark.createDataFrame(results).orderBy("RMSE_kWh")
print("\nRanked Model Comparison (Held-Out 20% Test Set):")
results_df.show(truncate=False)

# --- Cell 18 ---
best_row = sorted(results, key=lambda r: r["RMSE_kWh"])[0]
best_model_name = best_row["Model"]
best_model = fitted_models[best_model_name]
best_preds = test_predictions[best_model_name]

print(f"Best Performing Model: {best_model_name} (RMSE={best_row['RMSE_kWh']}, MAE={best_row['MAE_kWh']}, R2={best_row['R2']})")

tree_model_name = best_model_name if hasattr(best_model, "featureImportances") else "Random Forest Regressor"
tree_model = fitted_models[tree_model_name]

meta = (
    prep_model.transform(train_df.limit(1)).schema["raw_features"].metadata.get("ml_attr", {}).get("attrs", {})
    or train_prepared.schema["features"].metadata.get("ml_attr", {}).get("attrs", {})
)
idx_to_name = {}
for group in meta.values():
    for attr in group:
        idx_to_name[attr["idx"]] = attr["name"]

importances = tree_model.featureImportances.toArray()
fi_rows = sorted(
    [
        {"Feature": idx_to_name.get(i, f"feature_{i}"), "Importance": round(float(val), 6)}
        for i, val in enumerate(importances)
    ],
    key=lambda x: x["Importance"],
    reverse=True,
)[:15]

fi_df = spark.createDataFrame(fi_rows)
print(f"Top 15 Feature Importances ({tree_model_name}):")
fi_df.show(15, truncate=False)

residual_df = best_preds.withColumn("residual_kwh", F.col("prediction") - F.col("label"))
station_err_df = (
    residual_df.groupBy("Location_Information")
    .agg(
        F.count("*").alias("test_sessions"),
        F.round(F.sqrt(F.avg(F.pow("residual_kwh", 2))), 3).alias("station_rmse"),
        F.round(F.avg(F.abs("residual_kwh")), 3).alias("station_mae"),
        F.round(F.avg("label"), 2).alias("actual_avg_kwh"),
        F.round(F.avg("prediction"), 2).alias("pred_avg_kwh"),
    )
    .orderBy(F.desc("test_sessions"))
)
print("Station-Level Error Diagnostics (Best Model):")
station_err_df.show(20, truncate=False)

# Post-prediction Spark SQL monitoring summary by Time-of-Use tariff period
residual_df.createOrReplaceTempView("ev_predictions")
tou_pred_sql = spark.sql('''
    SELECT
        tou_period,
        COUNT(*) AS test_sessions,
        ROUND(SUM(label) / 1000.0, 2) AS actual_mwh,
        ROUND(SUM(prediction) / 1000.0, 2) AS pred_mwh,
        ROUND(SQRT(AVG(POWER(residual_kwh, 2))), 3) AS rmse_kwh
    FROM ev_predictions
    GROUP BY tou_period
    ORDER BY test_sessions DESC
''')
print("Spark SQL Post-Prediction Monitoring Summary (20% Held-Out Test Set):")
tou_pred_sql.show(truncate=False)

# Single-session inference helper demonstrated on 3 real held-out test scenarios
def predict_session_kwh(raw_session_df):
    enriched = attach_historical_profiles(raw_session_df, is_train=False)
    for nc in direct_num_cols + impute_cols:
        enriched = enriched.withColumn(nc, F.col(nc).cast(DoubleType()))
    prepared = prep_model.transform(enriched)
    scored = best_model.transform(prepared)
    return scored.select(
        "Location_Information",
        "tou_period",
        F.round("session_duration_min", 1).alias("duration_min"),
        F.round("Transaction_Power_kWh", 2).alias("actual_kwh"),
        F.round("prediction", 2).alias("predicted_kwh"),
        F.round(F.abs(F.col("prediction") - F.col("Transaction_Power_kWh")), 2).alias("abs_error_kwh"),
    )

demo_cases = (
    test_raw.filter(F.col("tou_period") == "Peak").limit(1)
    .unionByName(test_raw.filter(F.col("tou_period") == "Off-Peak").limit(1))
    .unionByName(test_raw.filter(F.col("tou_period") == "Sharp").limit(1))
)
print("Live Single-Session Demand Inference Demo (Best Model):")
predict_session_kwh(demo_cases).show(truncate=False)

# --- Cell 20 ---
def export_single_csv(sdf, filename, target_dir=EXPORT_DIR):
    pdf = sdf.toPandas()
    out_file = os.path.join(target_dir, filename)
    pdf.to_csv(out_file, index=False)
    print(f"Saved {filename:<38s} | {len(pdf):>6,} rows")

export_single_csv(
    clean_df.withColumn("year_month", F.date_format("Start_Time", "yyyy-MM"))
    .groupBy("year_month", "year", "month")
    .agg(
        F.count("*").alias("sessions"),
        F.round(F.sum("Transaction_Power_kWh"), 2).alias("total_kwh"),
        F.round(F.avg("Transaction_Power_kWh"), 2).alias("avg_kwh"),
        F.round(F.avg("session_duration_min"), 2).alias("avg_duration_min"),
        F.round(F.avg("Is_abnormal") * 100, 2).alias("abnormal_pct"),
    )
    .orderBy("year_month"),
    "01_monthly_demand_trend.csv",
)

export_single_csv(
    clean_df.groupBy("day_of_week", "start_hour")
    .agg(
        F.count("*").alias("sessions"),
        F.round(F.sum("Transaction_Power_kWh"), 2).alias("total_kwh"),
        F.round(F.avg("Transaction_Power_kWh"), 2).alias("avg_kwh"),
    )
    .orderBy("day_of_week", "start_hour"),
    "02_hourly_weekday_heatmap.csv",
)

export_single_csv(
    clean_df.groupBy("tou_period", "is_weekend")
    .agg(
        F.count("*").alias("sessions"),
        F.round(F.sum("Transaction_Power_kWh"), 2).alias("total_kwh"),
        F.round(F.avg("Transaction_Power_kWh"), 2).alias("avg_kwh"),
        F.round(F.avg("Transaction_Amount_Yuan"), 2).alias("avg_amount_yuan"),
    ),
    "03_tou_tariff_summary.csv",
)

export_single_csv(
    clean_df.groupBy("Location_Information", "District_Name")
    .agg(
        F.count("*").alias("sessions"),
        F.countDistinct("Charging_Post_ID").alias("active_posts"),
        F.countDistinct("User_ID").alias("unique_users"),
        F.round(F.sum("Transaction_Power_kWh"), 2).alias("total_kwh"),
        F.round(F.avg("Transaction_Power_kWh"), 2).alias("avg_kwh"),
        F.round(F.avg("session_duration_min"), 2).alias("avg_duration_min"),
        F.round(F.avg("Is_abnormal") * 100, 2).alias("abnormal_pct"),
    )
    .orderBy(F.desc("total_kwh")),
    "04_station_performance.csv",
)

export_single_csv(
    clean_df.groupBy("Location_Information", "Charging_Post_ID")
    .agg(
        F.count("*").alias("sessions"),
        F.round(F.sum("Transaction_Power_kWh"), 2).alias("total_kwh"),
        F.round(F.avg("Transaction_Power_kWh"), 2).alias("avg_kwh"),
        F.round(F.avg("Is_abnormal") * 100, 2).alias("abnormal_pct"),
    )
    .orderBy(F.desc("total_kwh")),
    "05_post_utilization.csv",
)

export_single_csv(
    clean_df.withColumn("temp_bin", (F.floor(F.col("Temperature_C") / 5) * 5).cast("int"))
    .withColumn("rain_flag", F.when(F.col("Precipitation_mm") > 0, "Rain").otherwise("Dry"))
    .groupBy("temp_bin", "rain_flag")
    .agg(
        F.count("*").alias("sessions"),
        F.round(F.avg("Transaction_Power_kWh"), 2).alias("avg_kwh"),
        F.round(F.avg("Relative_Humidity_Pct"), 1).alias("avg_humidity"),
    )
    .orderBy("temp_bin", "rain_flag"),
    "06_weather_demand_bins.csv",
)

export_single_csv(
    clean_df.groupBy("Location_Information", "year")
    .agg(
        F.count("*").alias("sessions"),
        F.sum("Is_full_charge").alias("full_charge_cnt"),
        F.sum("Is_user_stop").alias("user_stop_cnt"),
        F.sum("Is_nonsystem_fault").alias("nonsystem_fault_cnt"),
        F.sum("Is_system_issue").alias("system_issue_cnt"),
        F.sum("Is_EV_fault").alias("ev_fault_cnt"),
        F.sum("Is_other_fault").alias("other_fault_cnt"),
        F.sum("Is_abnormal").alias("abnormal_cnt"),
    ),
    "07_termination_fault_breakdown.csv",
)

sample_frac = min(1.0, 12000.0 / clean_count)
export_single_csv(
    clean_df.sample(withReplacement=False, fraction=sample_frac, seed=42).select(
        "Location_Information", "District_Name", "tou_period", "start_hour", "day_of_week",
        "month", "year", "is_weekend", "Transaction_Power_kWh",
        "session_duration_min", "queue_wait_min", "Temperature_C",
        "Relative_Humidity_Pct", "Precipitation_mm", "Is_full_charge", "Is_abnormal"
    ),
    "08_session_sample_12k.csv",
)

export_single_csv(results_df, "09_model_comparison_metrics.csv")
export_single_csv(fi_df, "10_feature_importance.csv")

pred_sample_frac = min(1.0, 10000.0 / test_prepared.count())
export_single_csv(
    residual_df.sample(withReplacement=False, fraction=pred_sample_frac, seed=42).select(
        "Location_Information", "District_Name", "tou_period",
        F.round("label", 3).alias("actual_kwh"),
        F.round("prediction", 3).alias("predicted_kwh"),
        F.round("residual_kwh", 3).alias("residual_kwh"),
    ),
    "11_actual_vs_predicted_sample.csv",
)

user_freq = (
    clean_df.groupBy("User_ID")
    .agg(
        F.count("*").alias("user_sessions"),
        F.sum("Transaction_Power_kWh").alias("user_kwh"),
        F.avg("Transaction_Power_kWh").alias("user_avg_kwh"),
    )
    .withColumn(
        "frequency_tier",
        F.when(F.col("user_sessions") == 1, "1 Session (One-Time)")
         .when(F.col("user_sessions") <= 5, "2-5 Sessions (Occasional)")
         .when(F.col("user_sessions") <= 20, "6-20 Sessions (Regular)")
         .otherwise("21+ Sessions (High-Frequency)")
    )
    .groupBy("frequency_tier")
    .agg(
        F.count("*").alias("users"),
        F.sum("user_sessions").alias("total_sessions"),
        F.round(F.sum("user_kwh"), 2).alias("total_kwh"),
        F.round(F.avg("user_avg_kwh"), 2).alias("avg_kwh_per_session"),
    )
)
export_single_csv(user_freq, "12_user_frequency_segments.csv")

export_single_csv(results_df, "model_comparison_metrics.csv", target_dir=BENCH_DIR)
export_single_csv(fi_df, "feature_importance.csv", target_dir=BENCH_DIR)
export_single_csv(station_err_df, "station_error_diagnostics.csv", target_dir=BENCH_DIR)

audit_payload = {
    "student": "Rohit Jha",
    "cuid": "11782276",
    "spark_version": spark.version,
    "spark_master": spark.sparkContext.master,
    "hostname": socket.gethostname(),
    "username": getpass.getuser(),
    "platform": platform.platform(),
    "raw_rows": raw_count,
    "raw_columns": len(orig_cols),
    "distinct_dtypes": sorted(dtype_set),
    "clean_rows": clean_count,
    "retention_pct": retention_pct,
    "train_rows": train_count,
    "test_rows": test_count,
    "modelling_orig_cols_retained": retained_count,
    "modelling_orig_cols_pct": round(retained_count / len(orig_cols) * 100, 1),
    "correlations": correlations,
    "models": sorted(results, key=lambda r: r["RMSE_kWh"]),
    "best_model": best_row,
    "top_features": fi_rows,
    "total_mwh": round(clean_df.agg(F.sum("Transaction_Power_kWh")).collect()[0][0] / 1000.0, 2),
    "mean_kwh": round(clean_df.agg(F.avg("Transaction_Power_kWh")).collect()[0][0], 2),
    "median_kwh": round(float(clean_df.approxQuantile("Transaction_Power_kWh", [0.5], 1e-5)[0]), 2),
    "max_kwh": round(clean_df.agg(F.max("Transaction_Power_kWh")).collect()[0][0], 2),
    "unique_stations": clean_df.select("Location_Information").distinct().count(),
    "unique_districts": clean_df.select("District_Name").distinct().count(),
    "unique_posts": clean_df.select("Charging_Post_ID").distinct().count(),
    "unique_users": clean_df.select("User_ID").distinct().count(),
}
with open(os.path.join(BENCH_DIR, "data_quality_audit.json"), "w", encoding="utf-8") as jf:
    json.dump(audit_payload, jf, indent=2)
print("Saved data_quality_audit.json")

# --- Cell 22 ---
clean_df.unpersist()
train_raw.unpersist()
test_raw.unpersist()
train_df.unpersist()
test_df.unpersist()
train_prepared.unpersist()
test_prepared.unpersist()
spark.stop()
print("SparkSession stopped cleanly.")
