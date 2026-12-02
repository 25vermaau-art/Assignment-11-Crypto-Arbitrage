import glob
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import udf
from pyspark.sql.types import DoubleType
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv1D, GlobalAveragePooling1D, Dense, Input


def run_spark_audit():
    spark = SparkSession.builder.master("local[*]").appName("ArbAudit").getOrCreate()
    whl_path = glob.glob("arb_audit/dist/*.whl")[0]
    spark.sparkContext.addPyFile(whl_path)

    from arb_audit import audit_trade

    df = spark.read.parquet("data/aligned_ticks.parquet")
    rdd_total = df.rdd.map(lambda r: audit_trade(float(r.spread), float(r.gas_fee))).sum()
    print("RDD audited net profit:", round(rdd_total, 2))

    audit_udf = udf(lambda s, g: audit_trade(s, g), DoubleType())
    audited_df = df.withColumn("net_audited", audit_udf("spread", "gas_fee"))
    audited_df.groupBy("target_win").avg("net_audited").show()
    spark.stop()


def train_tcn():
    df = pd.read_parquet("data/aligned_ticks.parquet")
    cols = ["spread", "gas_fee", "volatility", "latency_ms"]
    vals = df[cols].to_numpy(dtype=np.float32)

    seq_len = 8
    X, y = [], []
    for i in range(len(vals) - seq_len):
        X.append(vals[i : i + seq_len])
        y.append(vals[i + seq_len, 0])
    X, y = np.array(X), np.array(y)

    tcn = Sequential([
        Input(shape=(seq_len, len(cols))),
        Conv1D(16, kernel_size=2, padding="causal", dilation_rate=1, activation="relu"),
        Conv1D(16, kernel_size=2, padding="causal", dilation_rate=2, activation="relu"),
        Conv1D(16, kernel_size=2, padding="causal", dilation_rate=4, activation="relu"),
        GlobalAveragePooling1D(),
        Dense(1),
    ])
    tcn.compile(optimizer="adam", loss="mse")
    hist = tcn.fit(X, y, epochs=10, batch_size=16, verbose=0)
    print("Final TCN MSE loss:", round(float(hist.history["loss"][-1]), 4))


if __name__ == "__main__":
    run_spark_audit()
    train_tcn()
