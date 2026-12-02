import os
import json
import asyncio
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import h5py
import matplotlib.pyplot as plt
import seaborn as sns
from numpy.lib.stride_tricks import as_strided
from numba import guvectorize, njit, float64
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

os.makedirs("data", exist_ok=True)


def generate_logs(n=300):
    rng = np.random.default_rng(7)
    base_ts = pd.date_range("2026-11-01 10:00:00", periods=n, freq="200ms")
    btc = 65000 + np.cumsum(rng.normal(0, 8, n))

    bin_df = pd.DataFrame({
        "ts": base_ts,
        "bid": btc - rng.uniform(1, 4, n),
        "ask": btc + rng.uniform(1, 4, n),
        "vol": rng.uniform(0.5, 5.0, n),
    })
    cb_df = pd.DataFrame({
        "ts": base_ts + pd.to_timedelta(rng.integers(10, 90, n), unit="ms"),
        "bid": btc + rng.normal(4, 6, n),
        "ask": btc + rng.normal(9, 6, n),
        "vol": rng.uniform(0.5, 5.0, n),
    })
    uni_rows = []
    for i in range(n):
        uni_rows.append({
            "ts": str(base_ts[i] + pd.Timedelta(milliseconds=int(rng.integers(20, 140)))),
            "bid_uni": float(btc[i] + rng.normal(2, 10)),
            "gas_fee": float(rng.uniform(1.5, 12.0)),
            "volatility": float(rng.uniform(0.01, 0.08)),
            "latency_ms": float(rng.uniform(40, 450)),
        })

    bin_df.to_csv("data/binance.csv", index=False)
    cb_df.to_csv("data/coinbase.csv", index=False)
    with open("data/uniswap.json", "w") as f:
        json.dump(uni_rows, f)


class SlippageExceededError(Exception):
    pass


class ExchangeConnector:
    def __init__(self, name, max_slip=0.005):
        self.name = name
        self.max_slip = max_slip

    async def parse_ticks(self, path):
        raise NotImplementedError

    def verify_slippage(self, quote, fill):
        slip = abs(fill - quote) / quote
        if slip > self.max_slip:
            raise SlippageExceededError(f"{self.name}: slippage {slip:.4f} exceeded limit")
        return slip


class BinanceConnector(ExchangeConnector):
    async def parse_ticks(self, path):
        await asyncio.sleep(0.01)
        df = pd.read_csv(path)
        df["ts"] = pd.to_datetime(df["ts"])
        return df.sort_values("ts")


class CoinbaseConnector(ExchangeConnector):
    async def parse_ticks(self, path):
        await asyncio.sleep(0.01)
        df = pd.read_csv(path)
        df["ts"] = pd.to_datetime(df["ts"])
        return df.sort_values("ts")


class UniswapConnector(ExchangeConnector):
    async def parse_ticks(self, path):
        await asyncio.sleep(0.01)
        with open(path) as f:
            df = pd.DataFrame(json.load(f))
        df["ts"] = pd.to_datetime(df["ts"])
        return df.sort_values("ts")


async def align_order_books():
    b_ex = BinanceConnector("Binance")
    c_ex = CoinbaseConnector("Coinbase")
    u_ex = UniswapConnector("Uniswap")

    b_df, c_df, u_df = await asyncio.gather(
        b_ex.parse_ticks("data/binance.csv"),
        c_ex.parse_ticks("data/coinbase.csv"),
        u_ex.parse_ticks("data/uniswap.json"),
    )

    try:
        u_ex.verify_slippage(65000.0, 65500.0)
    except SlippageExceededError as err:
        print("Handled exception:", err)

    df = pd.merge_asof(b_df, c_df, on="ts", suffixes=("_bin", "_cb"), tolerance=pd.Timedelta("300ms"))
    df = pd.merge_asof(df, u_df, on="ts", tolerance=pd.Timedelta("300ms")).dropna().reset_index(drop=True)
    return df


def econometric_and_ml(df):
    df["spread"] = np.maximum(0, df["bid_cb"] - df["ask_bin"])
    df["conv_speed"] = 1000.0 / (df["latency_ms"] + 10.0)
    df["target_win"] = ((df["spread"] - df["gas_fee"]) > 2.0).astype(int)

    y, X = patsy.dmatrices("conv_speed ~ gas_fee * volatility + latency_ms", data=df, return_type="dataframe")
    ols_hac = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    print("\n--- Newey-West HAC OLS ---")
    print(ols_hac.summary().tables[1])

    X_ml = df[["spread", "gas_fee", "volatility", "latency_ms"]]
    y_ml = df["target_win"]
    X_tr, X_te, y_tr, y_te = train_test_split(X_ml, y_ml, test_size=0.25, random_state=42)

    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X_tr, y_tr)
    print("Arbitrage window classifier accuracy:", round(accuracy_score(y_te, clf.predict(X_te)), 3))
    df.to_parquet("data/aligned_ticks.parquet", partition_cols=["target_win"], index=False)


@guvectorize([(float64[:, :], float64[:])], "(n,n)->()", nopython=True)
def bellman_ford_arb(neg_log_rates, out):
    n = neg_log_rates.shape[0]
    dist = np.zeros(n, dtype=np.float64)
    for _ in range(n - 1):
        for u in range(n):
            for v in range(n):
                if dist[u] + neg_log_rates[u, v] < dist[v]:
                    dist[v] = dist[u] + neg_log_rates[u, v]
    found = 0.0
    for u in range(n):
        for v in range(n):
            if dist[u] + neg_log_rates[u, v] < dist[v] - 1e-9:
                found = 1.0
    out[0] = found


def numpy_and_numba_analysis(df):
    bids = df[["bid_bin", "bid_cb", "bid_uni"]].to_numpy()
    first_outer = np.subtract.outer(bids[0], bids[0])
    spread_tensor = bids[:, :, None] - bids[:, None, :]
    print("\nOuter spread matrix (t=0):\n", np.round(first_outer, 2))
    print("All-pairs tensor shape:", spread_tensor.shape)

    win = 10
    bin_bid = df["bid_bin"].to_numpy()
    rolling_bids = as_strided(bin_bid, shape=(len(bin_bid) - win + 1, win), strides=(bin_bid.strides[0], bin_bid.strides[0]))
    print("Rolling strided view shape:", rolling_bids.shape)

    rates = np.array([
        [[1.0, 0.0153, 65000.0], [65.3, 1.0, 4250000.0], [1 / 64900.0, 1 / 4240000.0, 1.0]],
        [[1.0, 0.0155, 65200.0], [65.1, 1.0, 4260000.0], [1 / 64800.0, 1 / 4230000.0, 1.0]],
    ])
    arb_flags = bellman_ford_arb(-np.log(rates))
    print("Triangular arb flags:", arb_flags)


@njit
def sim_slippage_pnl(bids, asks, vols, trade_size):
    pnl = np.empty(len(bids))
    for i in range(len(bids)):
        slip = 0.0005 * (trade_size / (vols[i] + 1e-6))
        buy_px = asks[i] * (1.0 + slip)
        sell_px = bids[i] * (1.0 - slip)
        pnl[i] = (sell_px - buy_px) * trade_size
    return pnl


def hdf5_and_plots(df):
    l2_dtype = np.dtype([
        ("ts", "i8"),
        ("bid", "f8"),
        ("ask", "f8"),
        ("vol", "f8"),
    ])
    rec = np.zeros(len(df), dtype=l2_dtype)
    rec["ts"] = df["ts"].astype("int64")
    rec["bid"] = df["bid_cb"].to_numpy()
    rec["ask"] = df["ask_bin"].to_numpy()
    rec["vol"] = df["vol_bin"].to_numpy()

    with h5py.File("data/l2_updates.h5", "w") as f:
        f.create_dataset("book", data=rec)
    with h5py.File("data/l2_updates.h5", "r") as f:
        loaded = f["book"][:]

    pnl = sim_slippage_pnl(loaded["bid"], loaded["ask"], loaded["vol"], 1.0)
    print("Mean slippage-adjusted PnL:", round(float(np.mean(pnl)), 3))

    lat_mat = pd.DataFrame(
        [[5, 110, 240], [115, 6, 260], [245, 255, 8]],
        index=["Binance", "Coinbase", "Uniswap"],
        columns=["Binance", "Coinbase", "Uniswap"],
    )
    plt.figure(figsize=(6, 4))
    sns.heatmap(lat_mat, annot=True, fmt="d", cmap="YlOrRd")
    plt.title("Cross-Exchange Latency (ms)")
    plt.tight_layout()
    plt.savefig("latency_heatmap.png")
    plt.close()

    delays = np.linspace(0, 500, 30)
    decay = np.mean(np.maximum(0, pnl)) * np.exp(-0.006 * delays)
    plt.figure(figsize=(6, 4))
    plt.plot(delays, decay, marker="o", markersize=3)
    plt.xlabel("Mempool Confirmation Delay (ms)")
    plt.ylabel("Expected Net Profit ($)")
    plt.title("Arbitrage Profit Decay vs Latency")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("profit_decay.png")
    plt.close()


if __name__ == "__main__":
    generate_logs()
    aligned_df = asyncio.run(align_order_books())
    econometric_and_ml(aligned_df)
    numpy_and_numba_analysis(aligned_df)
    hdf5_and_plots(aligned_df)
