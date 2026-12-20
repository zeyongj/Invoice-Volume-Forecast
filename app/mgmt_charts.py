#############################################
# Charts for management 给管理层看的图表
# Six charts built from the results above. Chart text is in English (Colab has no Chinese
# font by default); a Chinese caption is printed under each chart.
# 根据上面的结果画 6 张图。图里的文字用英文（Colab 默认没有中文字体），每张图下面会打印中文说明。
#############################################
import re as _re
import numpy as _np
import pandas as _pd
import matplotlib.pyplot as _plt
from matplotlib.ticker import FuncFormatter as _FF

_C = {"hist": "#1f2d3d", "fc": "#c8553d", "band": "#c8553d", "partial": "#8a8a8a",
      "est": "#e9a23b", "last": "#9fb3c8", "good": "#2a6f97"}
_THOUSANDS = _FF(lambda v, p: f"{v:,.0f}")


def _ascii(s):
    """English part of a bilingual method name, e.g. 'Theta 方法' -> 'Theta'."""
    s = str(s)
    if s.lower().startswith("average of"):
        return s.split(" incl")[0].strip() + " (with SimPrior)" if "SimPrior" in s else _re.sub(r"[^\x00-\x7f]+", "", s).strip()
    head = _re.split(r"[^\x00-\x7f]", s, maxsplit=1)[0]
    head = _re.sub(r"[\s(+×*/]+$", "", head).strip()
    return head.replace("Last year", "Last year x recent growth") if head == "Last year" else (head or s)


def management_charts(hist, partial, est_final, fcast, bt, board, chosen, as_of):
    """Return a list of (file_name, figure, caption_zh, caption_en).

    hist      : Series of complete months (Timestamp month-start index)
    partial   : Series of incomplete months as counted so far (Timestamp index), may be empty
    est_final : DataFrame (Timestamp index) with columns est, lo, hi, or None
    fcast     : DataFrame with month (Timestamp), forecast, lower95, upper95
    bt, board : backtest detail and method comparison (may be empty)
    chosen    : name of the method used for the forecast
    """
    _plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                          "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
    out = []
    fc = fcast.copy()
    fc["month"] = _pd.to_datetime(fc["month"])
    band = fc["lower95"].notna().all()

    # 1. The big picture 全貌：历史 + 预测 + 范围
    fig, ax = _plt.subplots(figsize=(11, 5))
    ax.plot(hist.index, hist.values, color=_C["hist"], lw=1.8, marker="o", ms=3, label="Actual (complete months)")
    if band:
        ax.fill_between(fc["month"], fc["lower95"], fc["upper95"], color=_C["band"], alpha=0.15,
                        label="95% range")
    ax.plot([hist.index[-1]] + list(fc["month"]), [hist.values[-1]] + list(fc["forecast"]),
            color=_C["fc"], lw=2, ls="--", label="Forecast")
    if partial is not None and len(partial):
        ax.scatter(partial.index, partial.values, marker="x", s=60, color=_C["partial"], zorder=3,
                   label="Incomplete month (count so far)")
    if est_final is not None and len(est_final):
        ax.errorbar(est_final.index, est_final["est"],
                    yerr=[est_final["est"] - est_final["lo"], est_final["hi"] - est_final["est"]],
                    fmt="D", color=_C["est"], mfc="white", capsize=4, zorder=4,
                    label="Incomplete month (estimated final)")
    ax.axvline(as_of, color="grey", ls=":", lw=1)
    ax.text(as_of, ax.get_ylim()[1], " data date", va="top", fontsize=8, color="grey")
    ax.yaxis.set_major_formatter(_THOUSANDS)
    ax.set_ylabel("Invoices per month")
    ax.set_title("Invoice volume: history and forecast")
    ax.legend(fontsize=8, loc="upper left")
    out.append(("chart1_history_and_forecast.png", fig,
                "图 1：全貌。黑线是数据已完整的月份，红色虚线是预测，浅红色带是有 95% 把握的范围（越往后越宽）。"
                "灰色叉是还在补传的月份目前的张数，不是最终数，所以没有用来预测。",
                "Chart 1: black = complete months, dashed red = forecast, shaded = 95% range. Grey crosses are "
                "months still filling up (not final, not used)."))

    # 2. Year by year 逐年对比（每年一条线）
    allm = _pd.concat([hist.rename("v").to_frame().assign(kind="actual"),
                       fc.set_index("month")["forecast"].rename("v").to_frame().assign(kind="forecast")])
    allm["year"], allm["mon"] = allm.index.year, allm.index.month
    years = sorted(allm["year"].unique())[-4:]
    cmap = _plt.get_cmap("Blues")
    fig, ax = _plt.subplots(figsize=(11, 5))
    for i, yr in enumerate(years):
        g = allm[allm["year"] == yr]
        a, f = g[g["kind"] == "actual"], g[g["kind"] == "forecast"]
        col = cmap(0.35 + 0.65 * i / max(1, len(years) - 1)) if len(f) == 0 else _C["fc"]
        if len(f) and len(a):
            col = "#7a3b2e"
        if len(a):
            ax.plot(a["mon"], a["v"], color=col, lw=2, marker="o", ms=4, label=f"{yr} actual")
        if len(f):
            xs, ys = list(f["mon"]), list(f["v"])
            if len(a):
                xs, ys = [a["mon"].iloc[-1]] + xs, [a["v"].iloc[-1]] + ys
            ax.plot(xs, ys, color=_C["fc"] if not len(a) else col, lw=2, ls="--", marker="s", ms=4,
                    label=f"{yr} forecast")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.yaxis.set_major_formatter(_THOUSANDS)
    ax.set_ylabel("Invoices per month")
    ax.set_title("Year by year: each line is one year")
    ax.legend(fontsize=8, ncol=2)
    out.append(("chart2_year_by_year.png", fig,
                "图 2：逐年对比。每条线是一年，横轴是 1 到 12 月；实线是实际数字，虚线是预测。"
                "线和线之间的距离就是同比增长，可以看出每年的季节高低是否一样。",
                "Chart 2: one line per year (solid = actual, dashed = forecast); the gap between lines is the "
                "year-over-year growth."))

    # 3. Annual totals 每年合计
    tot = allm.groupby(["year", "kind"])["v"].sum().unstack(fill_value=0.0)
    cnt = allm.groupby("year")["v"].size()
    tot = tot[cnt >= 12] if (cnt >= 12).any() else tot
    lo = fc.set_index("month")["lower95"].groupby(lambda d: d.year).sum()
    hi = fc.set_index("month")["upper95"].groupby(lambda d: d.year).sum()
    fig, ax = _plt.subplots(figsize=(11, 4.8))
    xs = _np.arange(len(tot))
    a = tot["actual"] if "actual" in tot else _pd.Series(0.0, index=tot.index)
    f = tot["forecast"] if "forecast" in tot else _pd.Series(0.0, index=tot.index)
    ax.bar(xs, a, color=_C["hist"], label="Actual")
    ax.bar(xs, f, bottom=a, color=_C["fc"], alpha=0.75, label="Forecast")
    for i, yr in enumerate(tot.index):
        total = a.loc[yr] + f.loc[yr]
        if f.loc[yr] > 0 and band and yr in lo.index:
            low = a.loc[yr] + lo.loc[yr]
            high = a.loc[yr] + hi.loc[yr]
            ax.errorbar(i, total, yerr=[[total - low], [high - total]], color="black", capsize=6, lw=1)
        top = total
        if f.loc[yr] > 0 and band and yr in hi.index:
            top = a.loc[yr] + hi.loc[yr]
        ax.text(i, top * 1.01, f"{total:,.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        if i > 0:
            prev = a.iloc[i - 1] + f.iloc[i - 1]
            ax.text(i, total * 0.5, f"{total / prev - 1:+.1%}\nvs prior year", ha="center", va="center",
                    fontsize=8, color="white")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(y) for y in tot.index])
    ax.yaxis.set_major_formatter(_THOUSANDS)
    ax.set_ylabel("Invoices per year")
    ax.set_title("Full-year totals (black line = range if every month landed at its low or high end)")
    ax.legend(fontsize=8, loc="upper left")
    out.append(("chart3_annual_totals.png", fig,
                "图 3：每年合计。深色是实际，红色是预测，柱子里写着和前一年比的增长。黑色竖线是全年合计的粗略范围："
                "假设每个月都落在范围的下限或上限，所以比实际可能的波动更宽。",
                "Chart 3: yearly totals (dark = actual, red = forecast) with growth vs the prior year. The black "
                "line is a deliberately wide range (every month at its low or high end)."))

    # 4. Next full forecast year, month by month 下一整年的每月预测
    fy = fc.assign(year=fc["month"].dt.year)
    full_years = [yr for yr, g in fy.groupby("year") if len(g) == 12]
    yr = full_years[0] if full_years else int(fy["year"].iloc[-1])
    g = fy[fy["year"] == yr].reset_index(drop=True)
    prev = []
    for d in g["month"]:
        p = d - _pd.DateOffset(years=1)
        v = _np.nan
        if p in hist.index:
            v = hist.loc[p]
        else:
            m = fc[fc["month"] == p]
            if len(m):
                v = m["forecast"].iloc[0]
        prev.append(v)
    fig, ax = _plt.subplots(figsize=(11, 4.8))
    xs = _np.arange(len(g))
    ax.bar(xs - 0.2, prev, width=0.4, color=_C["last"], label=f"{yr - 1} (actual or forecast)")
    ax.bar(xs + 0.2, g["forecast"], width=0.4, color=_C["fc"], label=f"{yr} forecast")
    if band:
        ax.errorbar(xs + 0.2, g["forecast"], yerr=[g["forecast"] - g["lower95"], g["upper95"] - g["forecast"]],
                    fmt="none", color="black", capsize=3, lw=1, label="95% range")
    for i, v in enumerate(g["forecast"]):
        ax.text(i + 0.2, v * 0.5, f"{v:,.0f}", ha="center", va="center", rotation=90, fontsize=8, color="white")
    ax.set_xticks(xs)
    ax.set_xticklabels(g["month"].dt.strftime("%b"))
    ax.yaxis.set_major_formatter(_THOUSANDS)
    ax.set_ylabel("Invoices per month")
    ax.set_title(f"{yr} month by month, next to the same month a year earlier (total {g['forecast'].sum():,.0f})")
    top = _np.nanmax(_np.r_[g["upper95"].values if band else g["forecast"].values, prev])
    ax.set_ylim(0, top * 1.18)
    ax.legend(fontsize=8, loc="upper left", ncol=3, framealpha=0.95)
    out.append((f"chart4_{yr}_by_month.png", fig,
                f"图 4：{yr} 年每个月的预测（红）和前一年同月（浅蓝）对比，黑色竖线是 95% 范围。"
                f"全年合计约 {g['forecast'].sum():,.0f} 张。",
                f"Chart 4: {yr} forecast by month (red) next to the same month a year earlier (light blue), with "
                "95% ranges."))

    # 5. How accurate were the methods in the backtest 回测准确度
    if bt is not None and len(bt) and board is not None and len(board):
        fig, (a1, a2) = _plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.4, 1]})
        b = board.sort_values("MAPE", ascending=False)
        cols = [_C["fc"] if m == chosen else "#b0b7bf" for m in b["model"]]
        a1.barh([_ascii(m) for m in b["model"]], b["MAPE"] * 100, color=cols)
        for i, v in enumerate(b["MAPE"] * 100):
            a1.text(v, i, f" {v:.1f}%", va="center", fontsize=8)
        a1.set_xlabel("Average error, % (lower is better)")
        a1.set_title("Backtest error by method (red = method used)")
        e = bt[bt["model"] == chosen]
        byh = e.groupby("horizon")["pct_error"].apply(lambda v: v.abs().mean() * 100)
        a2.bar(byh.index, byh.values, color=_C["fc"])
        for i, v in byh.items():
            a2.text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
        a2.set_xlabel("Months ahead")
        a2.set_ylabel("Average error, %")
        a2.set_title("Error of the method used, by months ahead")
        fig.tight_layout()
        out.append(("chart5_backtest_accuracy.png", fig,
                    "图 5：回测准确度。左边：假装站在过去各个月份做预测，再和后来的真实数字比，每种方法平均差多少（越短越好，"
                    "红色是现在用的方法）。右边：现在用的方法往后 1 个月、2 个月……平均差多少，通常越往后越大。",
                    "Chart 5: backtest error by method (red = method used) and, on the right, the error of the "
                    "method used by months ahead."))

        # 6. Track record: what it would have said one month ahead 回看：提前一个月的预测和实际
        one = e[e["horizon"] == 1].dropna(subset=["forecast", "actual"]).sort_values("month").iloc[-36:]
        if len(one):
            fig, ax = _plt.subplots(figsize=(11, 4.5))
            ax.plot(hist.index, hist.values, color=_C["hist"], lw=1.6, marker="o", ms=3, label="Actual")
            ax.plot(_pd.to_datetime(one["month"]), one["forecast"], color=_C["fc"], lw=0, marker="s", ms=6,
                    label="Forecast made one month earlier")
            for _, r in one.iterrows():
                ax.plot([_pd.Timestamp(r["month"])] * 2, [r["actual"], r["forecast"]], color=_C["fc"], lw=0.8)
            x0 = _pd.Timestamp(one["month"].min()) - _pd.DateOffset(months=6)
            ax.set_xlim(x0, hist.index[-1] + _pd.DateOffset(months=1))
            vis = _np.r_[hist[hist.index >= x0].values, one["forecast"].values]
            ax.set_ylim(_np.nanmin(vis) * 0.97, _np.nanmax(vis) * 1.03)
            ax.yaxis.set_major_formatter(_THOUSANDS)
            ax.set_ylabel("Invoices per month")
            ax.set_title("Track record: one-month-ahead forecasts of the method used vs what happened")
            ax.legend(fontsize=8)
            out.append(("chart6_track_record.png", fig,
                        "图 6：回看。红色方块是这个方法提前一个月会给出的预测，黑线是后来的实际数字，两者之间的短线就是误差。",
                        "Chart 6: what the method would have forecast one month ahead (red squares) against what "
                        "happened (black)."))
    return out
