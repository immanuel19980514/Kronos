# -*- coding: utf-8 -*-
"""
每日交易报告：把 start-end 区间内每根 K 线的预测结果标注在 K 线图上，输出图片（PNG）。

预测结果直接读数据库 C.TABLE_MAIN（daemon 已写入），不重新推理；
K 线数据固定从 freqtrade API 获取；没有预测结果的 K 线不标注（跳过）。

用法：
    python daily_kronos.py -c config/config_btc_5m.json
    python daily_kronos.py -c config/config_btc_5m.json --start 2026-11-25 --end 2026-11-26
    python daily_kronos.py -c config/config_btc_30m.json --start 2026-11-24 --end 2026-11-25
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# 标题含中文，指定中文字体（Windows 自带微软雅黑），并正常显示负号
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial", "Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei"]
matplotlib.rcParams["axes.unicode_minus"] = False

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

# ---- -c 提前扫描（import config 前设环境变量，与 daemon/evaluate 一致）----
for _i, _a in enumerate(sys.argv):
    if _a in ("-c", "--config") and _i + 1 < len(sys.argv):
        os.environ["KRONOS_CONFIG"] = sys.argv[_i + 1]
        break

import config as C  # noqa: E402
import datasource    # noqa: E402
import store         # noqa: E402


# ======================================================================
# 工具
# ======================================================================
def _parse_date(s: str) -> pd.Timestamp:
    """命令行日期串 -> UTC Timestamp（接受 '2026-11-25' 或 '2026-11-25 00:00'）"""
    t = pd.Timestamp(s)
    if t.tz is None:
        t = t.tz_localize("UTC")
    return t


def _default_range() -> tuple:
    """默认区间：昨天 0 点 UTC ~ 今天 0 点 UTC（刚好一天）"""
    now = pd.Timestamp.now(tz="UTC").normalize()   # 今天 0 点 UTC
    return now - pd.Timedelta(days=1), now


def _format_metric(v: float) -> str:
    """
    s_ret / s_mfe / s_mae 的显示格式：
      |v| -> round(3) -> *100 -> clamp[0, 9.9] -> 保留 1 位小数并去掉小数点（固定 2 字符）
      例: 0.0356 -> 36 / 0.1234 -> 99(clamp) / 0.0005 -> 01 / 0.15 -> 99(clamp)
    """
    x = abs(float(v))
    x = round(x, 3)
    x = x * 100.0
    if x > 9.9:
        x = 9.9
    if x < 0.0:
        x = 0.0
    #return str(int(round(x)))
    return f"{x:.1f}".replace(".", "")


def _load_db_preds(start_ts: int, end_ts: int) -> list:
    """
    从 C.TABLE_MAIN 读 [start_ts, end_ts) 区间的预测结果（不重新推理）。

    :return: dict 列表，键与绘图消费的一致：
             {origin_ts, ref_close, signal, ret, mfe, mae, confidence}
    """
    sql = (f"SELECT origin_ts, signal, s_ret, s_mfe, s_mae "
           f"FROM {C.TABLE_MAIN} "
           f"WHERE pair=? AND timeframe=? AND origin_ts>=? AND origin_ts<? and signal in ('short','long') "
           f"ORDER BY origin_ts")
    conn = store.connect()
    try:
        df = pd.read_sql_query(sql, conn,
                               params=[C.PAIR, C.TIMEFRAME, int(start_ts), int(end_ts)])
    finally:
        conn.close()

    preds = []
    for r in df.itertuples():
        preds.append({
            "origin_ts": int(r.origin_ts),
            "signal": r.signal or "flat",
            "ret": float(r.s_ret or 0.0),
            "mfe": float(r.s_mfe or 0.0),
            "mae": float(r.s_mae or 0.0),

        })
    print(f"[daily_kronos] 数据库 ({C.TABLE_MAIN}) 读到预测 {len(preds)} 条")
    return preds


def _load_klines(start_ts: int, end_ts: int) -> pd.DataFrame:
    """
    从 API 拉取覆盖 [start_ts, end_ts) 的 K 线，并按区间精确切片。

    freqtrade 接口按 "当前时刻 - limit 根" 取数、返回最新的 limit 根，
    所以 limit 需覆盖 start_ts 到当前时刻。
    """
    tf_sec = C.tf_seconds()
    limit = int((time.time() - start_ts) // tf_sec) + 10
    print(f"[daily_kronos] 从 API 拉取 {limit} 根 K 线")
    df, meta = datasource.load_klines(limit=limit, source="api", pair=C.PAIR)
    if meta.get("warn"):
        print(f"[daily_kronos] ⚠ {meta['warn']}")

    ts_col = df["timestamps"].dt.tz_localize(None)
    mask = ts_col >= pd.Timestamp(int(start_ts), unit="s")
    mask &= ts_col < pd.Timestamp(int(end_ts), unit="s")
    df = df[mask].reset_index(drop=True)
    if len(df) == 0:
        raise RuntimeError(
            f"API 未返回 {pd.Timestamp(start_ts, unit='s', tz='UTC')} ~ "
            f"{pd.Timestamp(end_ts, unit='s', tz='UTC')} 区间的 K 线")
    print(f"[daily_kronos] 区间内 K 线 {len(df)} 根")
    return df


# ======================================================================
# 绘图（K 线 + 4 行文本标注）
# ======================================================================
_CANDLE_UP = "#128a72"
_CANDLE_DOWN = "#d32f2f"
_SIG_LONG = "#128a72"          # 绿色
_SIG_SHORT = "#d32f2f"         # 红色


def _candles(ax, x, df_hist: pd.DataFrame, width: float):
    """简化版 K 线（只画历史区）。x 已是 date2num 坐标"""
    o = df_hist["open"].to_numpy(dtype=float)
    h = df_hist["high"].to_numpy(dtype=float)
    l = df_hist["low"].to_numpy(dtype=float)
    c = df_hist["close"].to_numpy(dtype=float)
    colors = np.where(c >= o, _CANDLE_UP, _CANDLE_DOWN)
    eps = max(c.mean() * 1e-6, 1e-12)
    ax.bar(x, np.maximum(np.abs(c - o), eps), width,
           bottom=np.minimum(o, c), color=colors, edgecolor=colors, lw=0.4)
    ax.vlines(x, l, h, colors=colors, lw=0.6)


def _draw_report(df: pd.DataFrame, origin_start_ts: int, origin_end_ts: int,
                 preds: list, out_path: str) -> str:
    """
    画区间 K 线 + 每根上方 4 行文本标注，存成图片（PNG）。

    :param df: 已切片到 [origin_start_ts, origin_end_ts) 的 K 线
    :param preds: _load_db_preds 返回的预测列表（没有预测的 K 线不标注）
    """
    tf_sec = C.tf_seconds()
    df_range = df.reset_index(drop=True)
    n = len(df_range)
    if n == 0:
        raise RuntimeError(f"start-end 区间无 K 线：{origin_start_ts} ~ {origin_end_ts}")

    # --- 计算 figsize：每根 K 线 0.12 英寸宽 + 4 行标注高度 ---
    bar_w = tf_sec / 86400.0 * 0.8      # 蜡烛宽度（日期轴单位：天）
    fig_w = max(16.0, n * 0.12)         # 至少 16 英寸宽，最多约 35 英寸（288 根 5m 单日）
    fig_h = 7.5
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # --- K 线 ---
    t_hist = mdates.date2num(
        pd.DatetimeIndex(pd.to_datetime(df_range["timestamps"])).to_pydatetime()
    )
    _candles(ax, t_hist, df_range, width=bar_w)

    # --- 预测文本标注 ---
    # K 线开盘时间(unix 秒, UTC) -> (x 坐标, 最高价, 最低价)
    ts_sec = pd.DatetimeIndex(df_range["timestamps"].dt.tz_localize(None)) \
        .astype("datetime64[s]").asi8
    ts_to_x = {}
    for i, ts in enumerate(ts_sec):
        ts_to_x[int(ts)] = (t_hist[i],
                            float(df_range["high"].iloc[i]),
                            float(df_range["low"].iloc[i]))

    y_max_global = df_range["high"].max()
    y_min_global = df_range["low"].min()
    price_range = y_max_global - y_min_global

    # 顶部留白：4 行文字（每行 row_step）都画在各自 K 线 high 之上
    row_step = price_range * 0.022            # 每行文字占的垂直高度
    top_margin = row_step * 4 + price_range * 0.02
    ax.set_ylim(y_min_global - price_range * 0.02,
                y_max_global + top_margin)
    gap = price_range * 0.004                 # 文字距 high 的间隙

    # 只标注在 K 线图中能找到对应 K 线的预测（没有预测的 K 线直接跳过）
    preds_in_range = [p for p in preds
                      if origin_start_ts <= p["origin_ts"] < origin_end_ts
                      and p["origin_ts"] in ts_to_x]
    # 需求 5.2：只有 short / long 才显示 3 行数值，flat 不标注
    preds_draw = [p for p in preds_in_range if p["signal"] in ("short", "long")]
    print(f"[daily_kronos] 区间内 K 线 {n} 根，标注 {len(preds_draw)} 根"
          f"（无预测或 flat 的 {n - len(preds_draw)} 根跳过）")

    for p in preds_draw:
        x_pos, hi_price, _ = ts_to_x.get(p["origin_ts"], (None, None, None))
        if x_pos is None:
            continue
        sig = p["signal"]
        color = _SIG_SHORT if sig == "short" else _SIG_LONG   # S 红 / L 绿
        base = hi_price + gap                # 紧贴该 K 线的 high 之上
        # 第 1 行：S / L（最上）
        ax.text(x_pos, base + 3 * row_step, "S" if sig == "short" else "L",
                color=color, ha="center", va="bottom",
                fontsize=8, fontweight="bold")
        # 第 2-4 行：ret / 有利幅度 / 不利幅度
        # 库里 s_mfe/s_mae 是价格口径（上行/下行），做空时有利与不利要对换，
        # 这样第 2 行永远是止盈空间、第 3 行永远是回撤风险。
        fav, adv = (p["mfe"], p["mae"]) if sig == "long" else (p["mae"], p["mfe"])
        vals = (_format_metric(p["ret"]),
                _format_metric(fav),
                _format_metric(adv))
        for k, v in enumerate(vals):
            ax.text(x_pos, base + (2 - k) * row_step, v,
                    color=color, ha="center", va="bottom", fontsize=5)

    # --- 格式化 x 轴：每小时一个刻度，只显示小时（如 14） ---
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H"))
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center", fontsize=7)
    ax.grid(alpha=0.25, lw=0.4)
    ax.tick_params(axis="y", labelsize=7)

    # --- 标题 ---
    pair_tag = C.PAIR.replace("/", "").replace(":", "")
    start_iso = pd.Timestamp(origin_start_ts, unit="s", tz="UTC").strftime("%Y-%m-%d")
    end_iso = pd.Timestamp(origin_end_ts, unit="s", tz="UTC").strftime("%Y-%m-%d")
    ax.set_title(
        f"Kronos 多空信号 | {pair_tag} {C.TIMEFRAME} | "
        f"{start_iso} ~ {end_iso} (UTC)\n",
        fontsize=10
    )
    ax.set_ylabel("Price")
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ======================================================================
# main
# ======================================================================
def main():
    ap = argparse.ArgumentParser(description="Kronos 每日交易报告")
    ap.add_argument("-c", "--config", default=None,
                    help="配置文件路径，默认 config/config.json")
    ap.add_argument("--start", default=None,
                    help="起始日期，如 2026-11-25；默认 = 昨天 0 点 UTC")
    ap.add_argument("--end", default=None,
                    help="结束日期，如 2026-11-26；默认 = 今天 0 点 UTC")
    args = ap.parse_args()

    start_ts, end_ts = _default_range()
    if args.start:
        start_ts = _parse_date(args.start)
    if args.end:
        end_ts = _parse_date(args.end)
    start_ts = int(start_ts.timestamp())
    end_ts = int(end_ts.timestamp())
    if end_ts <= start_ts:
        raise SystemExit(f"--end({end_ts}) 必须大于 --start({start_ts})")

    print(f"[daily_kronos] 报告区间: "
          f"{pd.Timestamp(start_ts, unit='s', tz='UTC').strftime('%Y-%m-%d %H:%M')}Z -> "
          f"{pd.Timestamp(end_ts, unit='s', tz='UTC').strftime('%Y-%m-%d %H:%M')}Z")
    print(f"[daily_kronos] 主产品={C.PAIR} timeframe={C.TIMEFRAME} 数据源=api")

    # 1. 读数据库里已有的预测结果（不重新推理）
    preds = _load_db_preds(start_ts, end_ts)
    if not preds:
        print("[daily_kronos] 该区间无预测结果，退出")
        return

    # 2. 从 API 拉 K 线
    df = _load_klines(start_ts, end_ts)

    # 3. 画图片
    pair_tag = C.PAIR.replace("/", "").replace(":", "")
    start_iso = pd.Timestamp(start_ts, unit="s", tz="UTC").strftime("%Y-%m-%d")
    now_tag = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    out_dir = os.path.join(_HERE, "data")
    out_path = os.path.join(
        out_dir, f"daily_kronos_{pair_tag}_{C.TIMEFRAME}_{start_iso}_{now_tag}.png")
    print(f"[daily_kronos] 生成图片 -> {out_path}")
    _draw_report(df, start_ts, end_ts, preds, out_path)
    print("[daily_kronos] ✓ 完成")


if __name__ == "__main__":
    main()
