"""Invoice Volume Forecast — portable desktop app (no installation).

Double-click the program. It starts a small private web page on this computer
(address 127.0.0.1, nothing is sent over the internet) and opens it in your
default browser. Paste the monthly invoice counts, press "开始预测 / Forecast",
and read or download the results and the report.

Engine: the same code as the Colab notebook "Invoice Volume Simple Forecast"
(see nb_engine.py), so the numbers are identical.

    python invoice_forecast_app.py               # start the app
    python invoice_forecast_app.py --selftest D  # run on the example data, write D/report.html
"""
from __future__ import annotations

import base64
import datetime as dt
import html
import io
import os
import re
import socket
import sys
import threading
import time
import traceback
import urllib.parse
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import nb_engine  # noqa: E402

APP_NAME = "发票量预测 Invoice Volume Forecast"
VERSION = "1.1 (2026-12)"
HERE = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
IDLE_EXIT_SECONDS = 4 * 3600
RESULTS: dict = {}
LAST_SEEN = [time.time()]

OLD_AVG = ["ETS / Holt-Winters 指数平滑", "SARIMA 季节性ARIMA", "Theta 方法",
           "Last year × recent growth 去年同月×近期增速"]
PLAIN_NAMES = {   # method -> (中文, English) in everyday words
    "Same month last year 去年同月": ("照搬去年同月", "Same month last year"),
    "Last year × recent growth 去年同月×近期增速": ("去年同月 × 近期增速", "Last year × recent growth"),
    "ETS / Holt-Winters 指数平滑": ("指数平滑（更看重近期，考虑季节）", "Exponential smoothing"),
    "SARIMA 季节性ARIMA": ("季节性 ARIMA（按过去起伏规律外推）", "Seasonal ARIMA"),
    "Theta 方法": ("Theta 方法（长期趋势 + 最新水平）", "Theta method"),
    "Trend + month regression 趋势+月份回归": ("趋势 + 月份回归", "Trend + month regression"),
    "Gradient boosting 梯度提升(机器学习)": ("机器学习（梯度提升）", "Machine learning (gradient boosting)"),
    "SimPrior 合成数据预训练模型（新）": ("SimPrior：用模拟数据预先训练的模型", "SimPrior (pre-trained on simulated series)"),
}


def example_data() -> str:
    with open(os.path.join(HERE, "example_data.txt"), encoding="utf-8") as fh:
        return fh.read()


# --------------------------------------------------------------------------------------------- page

CSS = """
figure{margin:18px 0 26px}figure img{max-width:100%;border:1px solid #e5e7eb;border-radius:6px}.cap{margin:6px 0 0;font-size:14px}
body{font-family:-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",Arial,sans-serif;max-width:980px;margin:24px auto;
padding:0 18px;color:#1f2328;line-height:1.55}
h1{font-size:24px;margin:.2em 0}h2{font-size:19px;margin-top:1.6em;border-bottom:1px solid #d0d7de;padding-bottom:4px}
h3{font-size:16px;margin-top:1.2em}.muted{color:#656d76;font-size:13px}
textarea{width:100%;height:260px;font-family:Consolas,Menlo,monospace;font-size:13px}
label{display:block;margin:10px 0 4px;font-weight:600}input,select{font-size:14px;padding:4px 6px}
.row{display:flex;gap:24px;flex-wrap:wrap}.row>div{min-width:200px}
button,.btn{background:#1f6feb;color:#fff;border:0;border-radius:6px;padding:9px 16px;font-size:15px;cursor:pointer;
text-decoration:none;display:inline-block;margin:6px 8px 6px 0}.btn.grey{background:#6e7781}.btn.red{background:#cf222e}
table{border-collapse:collapse;margin:8px 0;font-size:14px}td,th{border:1px solid #d0d7de;padding:4px 9px;text-align:right}
th{background:#f6f8fa}td:first-child,th:first-child{text-align:left}
.box{background:#f6f8fa;border:1px solid #d0d7de;border-radius:8px;padding:12px 16px;margin:12px 0}
.headline{font-size:18px;background:#ddf4ff;border:1px solid #54aeff;border-radius:8px;padding:12px 16px}
.summary p{margin:.5em 0}.err{background:#ffebe9;border:1px solid #ff8182;border-radius:8px;padding:12px 16px}
#busy{display:none;font-size:16px;color:#9a6700;margin:10px 0}img{max-width:100%}
@media print{.noprint{display:none}body{margin:0}}
"""


def page(body: str, title: str = APP_NAME) -> str:
    return (f"<!DOCTYPE html><html lang='zh'><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'><style>{CSS}</style></head>"
            f"<body>{body}</body></html>")


def form_page(data_text: str = "", as_of: str = "", days: int = 60, until: str = "", lang: str = "both",
              error: str = "") -> str:
    today = dt.date.today()
    as_of = as_of or today.isoformat()
    until = until or f"{today.year + 1}-12"
    err = f"<div class='err'><b>没能算出来 Could not run:</b><br>{error}</div>" if error else ""
    sel = lambda v: " selected" if lang == v else ""  # noqa: E731
    return page(f"""
<h1>📈 {APP_NAME}</h1>
<p class='muted'>版本 {VERSION} · 所有计算都在这台电脑上完成，数据不会上传。All calculations run on this computer; nothing is uploaded.</p>
{err}
<div class='box'><b>怎么用（3 步）</b><br>
1. 从 Excel 复制两列（月份、发票张数）粘贴到下面的框里，每行一个月，例如 <code>2023-01&nbsp;&nbsp;6570</code>。至少需要 24 个完整月份。<br>
2. 填"取数日期"（这些数字是哪天导出的）。月底后不到"完整所需天数"的月份还在补传，会自动跳过。<br>
3. 点"开始预测"，等 10 到 40 秒。结果页可以下载报告（HTML，可另存为 PDF）和预测表。<br>
<span class='muted'>How to use: paste two columns (month, invoice count), set the date the numbers were pulled, press Forecast.</span></div>
<form method='post' action='/run' onsubmit="document.getElementById('busy').style.display='block'">
<label>每月发票张数 Monthly invoice counts</label>
<textarea name='data' placeholder='2022-01	5746&#10;2022-02	5876&#10;...'>{html.escape(data_text)}</textarea>
<div class='row'>
<div><label>取数日期 Data date</label><input type='date' name='as_of' value='{html.escape(as_of)}'></div>
<div><label>月底后多少天算完整 Days until complete</label><input type='number' name='days' min='0' max='180' value='{days}'></div>
<div><label>预测到哪个月 Forecast until</label><input type='month' name='until' value='{html.escape(until)}'></div>
<div><label>报告语言 Report language</label><select name='lang'>
<option value='both'{sel('both')}>中英双语 Both</option><option value='zh'{sel('zh')}>中文</option>
<option value='en'{sel('en')}>English</option></select></div></div>
<p><button type='submit'>开始预测 Forecast</button>
<a class='btn grey' href='/example'>载入示例数据（模拟）Load example</a>
<a class='btn red' href='/quit' onclick="return confirm('退出程序？Quit the app?')">退出 Quit</a></p>
<div id='busy'>⏳ 正在计算，请稍候（10 到 40 秒）… Working…</div>
</form>
<p class='muted'>关闭浏览器标签不会退出程序；用完请点"退出"。Closing the tab does not stop the app; use Quit when done.</p>
""")


# ------------------------------------------------------------------------------------------ report

def _fmt_pct(v):
    return "–" if pd.isna(v) else f"{v:.1%}"


def charts_html(ns, zh_on=True, en_on=True) -> str:
    """The six management charts (same code as the Colab notebooks), embedded as images."""
    import mgmt_charts
    part = ns["skipped"].copy()
    part.index = part.index.to_timestamp()
    fc = ns["fc"].copy()
    fc["month"] = pd.to_datetime(fc["month"] + "-01")
    blocks = []
    for name, fig, cap_zh, cap_en in mgmt_charts.management_charts(
            ns["y"], part, None, fc, ns["bt"], ns["board"], ns["BEST"], ns["as_of"]):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        cap = (f"<p class='cap'>{html.escape(cap_zh)}</p>" if zh_on else "") + \
              (f"<p class='cap muted'>{html.escape(cap_en)}</p>" if en_on else "")
        blocks.append(f"<figure><img alt='{html.escape(name)}' "
                      f"src='data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}'>{cap}</figure>")
    return "\n".join(blocks)


def comparison(ns) -> pd.DataFrame:
    """Backtest error of each method plus the previous 4-model average (with the growth rule)."""
    bt, board = ns["bt"], ns["board"]
    if not len(bt):
        return pd.DataFrame()
    piv = bt.pivot_table(index=["origin", "horizon"], columns="model", values="forecast")
    act = bt.groupby(["origin", "horizon"])["actual"].first()
    rows = []
    if all(m in piv for m in OLD_AVG):
        f = piv[OLD_AVG].mean(axis=1)
        e = (f - act) / act
        rows.append({"model": "PREVIOUS", "MAPE": e.abs().mean(), "bias": e.mean(), "tests": len(e)})
    b = board[["model", "MAPE", "bias", "tests"]].copy()
    return pd.concat([b, pd.DataFrame(rows)], ignore_index=True).sort_values("MAPE").reset_index(drop=True)


def report_html(ns, meta: dict, toolbar: str = "") -> str:
    y, skipped, fc, board, best = ns["y"], ns["skipped"], ns["fc"], ns["board"], ns["BEST"]
    lang = meta["lang"]
    zh_on, en_on = lang in ("both", "zh"), lang in ("both", "en")
    years = fc.assign(yr=fc["month"].str[:4]).groupby("yr")
    full = [(yr, g) for yr, g in years if len(g) == 12]
    last12 = y.iloc[-12:].sum()
    cmp_df = comparison(ns)
    rec = cmp_df.set_index("model").loc[best] if len(cmp_df) and best in set(cmp_df["model"]) else None
    prev = cmp_df.set_index("model").loc["PREVIOUS"] if len(cmp_df) and "PREVIOUS" in set(cmp_df["model"]) else None
    naive = cmp_df.set_index("model").loc["Same month last year 去年同月"] \
        if len(cmp_df) and "Same month last year 去年同月" in set(cmp_df["model"]) else None
    singles = cmp_df[~cmp_df["model"].isin([best, "PREVIOUS"])] if len(cmp_df) else cmp_df
    best_single = singles.iloc[0] if len(singles) else None

    # ---- headline
    nxt = fc.iloc[0]
    hz, he = [], []
    if full:
        yr, g = full[0]
        t = g["forecast"].sum()
        hz.append(f"{yr} 年全年预计约 <b>{round(t, -2):,.0f}</b> 张，比最近 12 个完整月份（{last12:,.0f} 张）"
                  f"{'多' if t >= last12 else '少'} {abs(t / last12 - 1):.0%}。")
        he.append(f"The full year {yr} is expected at about <b>{round(t, -2):,.0f}</b> invoices, "
                  f"{abs(t / last12 - 1):.0%} {'more' if t >= last12 else 'less'} than the latest 12 complete months "
                  f"({last12:,.0f}).")
    hz.append(f"下一个月（{nxt['month']}）约 {nxt['forecast']:,.0f} 张，95% 把握在 {nxt['lower95']:,.0f} 到 "
              f"{nxt['upper95']:,.0f} 之间。")
    he.append(f"Next month ({nxt['month']}): about {nxt['forecast']:,.0f}, 95% range {nxt['lower95']:,.0f}–"
              f"{nxt['upper95']:,.0f}.")
    headline = ("<p>" + "".join(hz) + "</p>" if zh_on else "") + ("<p>" + "".join(he) + "</p>" if en_on else "")

    summ = "".join(f"<p>{html.escape(p)}</p>" for p in ns["MANAGEMENT_SUMMARY"].split("\n\n") if p.strip())

    rows = "".join(f"<tr><td>{r['month']}</td><td>{r['forecast']:,.0f}</td><td>{r['lower95']:,.0f}</td>"
                   f"<td>{r['upper95']:,.0f}</td></tr>" for _, r in fc.iterrows())
    yr_rows = "".join(f"<tr><td>{yr}</td><td>{g['forecast'].sum():,.0f}</td></tr>" for yr, g in full)
    fc_table = (f"<table><tr><th>月份 Month</th><th>预测 Forecast</th><th>95% 下限 Low</th><th>95% 上限 High</th></tr>"
                f"{rows}</table>" + (f"<table><tr><th>年份 Year</th><th>全年合计 Total</th></tr>{yr_rows}</table>"
                                     if yr_rows else ""))

    def mname(m, zh=True):
        if m == best:
            return "★ 推荐：四种方法的平均（含 SimPrior）" if zh else "★ Recommended: average of 4 methods (incl. SimPrior)"
        if m == "PREVIOUS":
            return "之前的做法：四种方法的平均（含\"去年同月×增速\"）" if zh else "Previous method: 4-method average (with the growth rule)"
        z, e = PLAIN_NAMES.get(m, (m, m))
        return z if zh else e

    cmp_rows = "".join(
        f"<tr><td>{html.escape(mname(r['model'], zh_on))}</td><td>{_fmt_pct(r['MAPE'])}</td>"
        f"<td>{r['bias']:+.1%}</td><td>{int(r['tests'])}</td></tr>" for _, r in cmp_df.iterrows())
    cmp_table = (f"<table><tr><th>方法 Method</th><th>平均误差 MAPE</th><th>偏差 Bias</th><th>检验次数 Tests</th></tr>"
                 f"{cmp_rows}</table>") if len(cmp_df) else "<p>数据太短，没有做回测。</p>"

    # ---- improvement sentences (computed from this data's own backtest)
    imp_zh, imp_en = [], []
    if rec is not None and prev is not None:
        d = prev["MAPE"] - rec["MAPE"]
        imp_zh.append(f"和之前的做法（含\"去年同月×增速\"的四种方法平均）比，推荐方法的平均误差从 {prev['MAPE']:.1%} "
                      f"{'降到' if d > 0 else '变为'} {rec['MAPE']:.1%}（{'少' if d > 0 else '多'} {abs(d) * 100:.1f} 个百分点，"
                      f"相对{'减少' if d > 0 else '增加'} {abs(d) / prev['MAPE']:.0%}）。")
        imp_en.append(f"Compared with the previous method (a 4-method average with the growth rule), the average error went "
                      f"from {prev['MAPE']:.1%} to {rec['MAPE']:.1%} ({abs(d) * 100:.1f} points, "
                      f"{abs(d) / prev['MAPE']:.0%} {'lower' if d > 0 else 'higher'}).")
    if rec is not None and naive is not None:
        imp_zh.append(f"和最简单的\"照搬去年同月\"比，误差从 {naive['MAPE']:.1%} 降到 {rec['MAPE']:.1%}。")
        imp_en.append(f"Against simply copying last year's month: {naive['MAPE']:.1%} vs {rec['MAPE']:.1%}.")
    if rec is not None and best_single is not None and best_single["MAPE"] < rec["MAPE"]:
        imp_zh.append(f"在这份数据的回测里，单一方法\"{mname(best_single['model'])}\"更准（{best_single['MAPE']:.1%}）。"
                      "我们仍然用平均，因为只有几年数据时，谁在回测里最准很大程度是碰运气，换个时间段就可能换人；"
                      "固定取平均在大量测试里更稳。")
        imp_en.append(f"In this data's backtest the single method '{mname(best_single['model'], False)}' did better "
                      f"({best_single['MAPE']:.1%}). We still use the average: with a few years of data the backtest "
                      "winner is largely luck, and a fixed average was steadier in large tests.")
    n_tests = int(rec["tests"]) if rec is not None else 0
    n_orig = ns["bt"]["origin"].nunique() if len(ns["bt"]) else 0
    imp_zh.append(f"注意：这些比较只基于 {n_orig} 个检验起点、{n_tests} 次预测，样本小，差别不一定可靠。")
    imp_en.append(f"Caution: these comparisons rest on {n_orig} starting points and {n_tests} forecasts, so small "
                  "differences may not be reliable.")
    bias = rec["bias"] if rec is not None else np.nan

    tz = f"""
<h3>1. 用了哪些数据</h3>
<p>{y.index[0]:%Y-%m} 到 {y.index[-1]:%Y-%m} 共 {len(y)} 个已经补齐的月份。{
    ('、'.join(str(p) for p in skipped.index) + ' 的发票还在补传，数字不是最终的，没有用（用了会让预测偏低）。') if len(skipped) else ''}</p>
<h3>2. 怎么预测的（不需要数学背景）</h3>
<p>我们同时用四种方法各算一遍，再取平均：</p>
<ul><li><b>指数平滑</b>：越近的月份越重要，同时考虑每年固定的淡季、旺季。</li>
<li><b>季节性 ARIMA</b>：从过去的起伏规律往后推。</li>
<li><b>Theta 方法</b>：把长期趋势和最新的水平结合起来，在国际预测比赛中一向表现稳定。</li>
<li><b>SimPrior（新）</b>：先让模型"看过"几千条模拟的发票量走势（有加速、有放缓、有季节、有随机波动），学会这类数据的一般规律，
再拿来预测我们的数据。好比一位看过很多公司账的老会计，不会被我们这三年数据里的偶然起伏带偏。</li></ul>
<p>为什么取平均而不是挑"最准"的一个？每种方法都有自己的盲点，平均能互相抵消。只有三年左右的数据时，
"回测里最准"的方法换个时间段往往就不准了；我们在 400 组模拟数据上验证过，固定取平均比每次挑一个更准。</p>
<h3>3. 预测有多准（回测）</h3>
<p>做法：假装站在过去某个月，只用当时已有的数据往后预测 1 到 6 个月，再和后来的真实数字比，重复 {n_orig} 次。</p>
{cmp_table}
<p>{''.join(imp_zh)}</p>
<p>偏差 {('+' if bias >= 0 else '') + f'{bias:.1%}' if not pd.isna(bias) else '–'}：{'正数表示过去预测平均偏高' if not pd.isna(bias) and bias > 0 else '负数表示过去预测平均偏低'}。
{'几乎所有方法都偏高，说明最近增长在放缓，而过去的数据还看不出来；实际结果落在预测区间偏下的位置也属正常。' if not pd.isna(bias) and bias > 0.015 else ''}</p>
<h3>4. 怎么看 95% 范围</h3>
<p>每个月的"下限到上限"表示：按过去的预测误差，大约 20 次里有 19 次实际数会落在这个范围内。范围越往后越宽，因为越远越难预测。
做计划时，可以用预测值做正常安排，用上限考虑人手和外包产能的余量。</p>
<h3>5. 局限，什么时候要人工调整</h3>
<ul><li>预测只看过去的张数，不知道新签或流失的客户、合同变化、系统切换等。有这些变化时要人工调整。</li>
<li>数据只有几年，模型无法判断很长期的趋势；每月补齐数据后重新运行一次，预测会自动更新。</li>
<li>如果某月因为特殊原因（系统故障、一次性补录）特别高或低，建议先核实再使用。</li></ul>
<h3>6. 术语</h3>
<ul><li><b>MAPE（平均误差）</b>：预测和实际差多少，按百分比平均。3% 表示平均每月差约 3%。</li>
<li><b>回测</b>：用过去的数据检验方法，像"模拟考试"。</li>
<li><b>补传</b>：发票在月底后陆续上传，所以最近几个月的数字还会变大。</li></ul>"""
    te = f"""
<h3>1. Data used</h3>
<p>{len(y)} complete months, {y.index[0]:%Y-%m} to {y.index[-1]:%Y-%m}.{
    (' ' + ', '.join(str(p) for p in skipped.index) + ' are left out because invoices are still being uploaded (using them would pull the forecast down).') if len(skipped) else ''}</p>
<h3>2. How the forecast is made</h3>
<p>Four methods each make a forecast and we take the average: exponential smoothing (recent months count more, with
seasonality), seasonal ARIMA (projects past ups and downs), the Theta method (long-run trend plus latest level), and
SimPrior, a new model trained in advance on thousands of simulated invoice-volume series, like an experienced
accountant who has seen many companies' books and is not misled by the quirks of our few years of data. Averaging
cancels each method's blind spots; with a few years of data, the "best" method in a backtest often changes, and a fixed
average was more accurate in 400 simulated tests.</p>
<h3>3. How accurate (backtest)</h3>
<p>We pretended to stand at {n_orig} past months, forecast 1–6 months ahead with only the data available then, and
compared with what really happened.</p>{cmp_table if not zh_on else ''}
<p>{' '.join(imp_en)}</p>
<h3>4. Reading the 95% range</h3>
<p>About 19 times out of 20 the actual number should land inside the range. It widens further out. Plan on the
forecast; use the upper end to size staffing and outsourcing headroom.</p>
<h3>5. Limits</h3>
<p>The forecast only knows past invoice counts, not new or lost clients, contract changes or system switches; adjust for
those by hand. Re-run each month once the data is complete.</p>"""

    body = f"""{toolbar}
<h1>发票量预测报告 Invoice Volume Forecast Report</h1>
<p class='muted'>数据截至 Data as of {meta['as_of']} · 生成 Generated {meta['generated']} · 版本 {VERSION}</p>
<h2>一句话结论 Headline</h2><div class='headline'>{headline}</div>
<h2>给管理层的摘要 Management summary</h2><div class='summary'>{summ}</div>
<h2>图表 Charts</h2>{charts_html(ns, zh_on, en_on)}
<h2>预测明细 Forecast table</h2>{fc_table}
<h2>技术报告（写给不懂技术的读者）Technical report for non-technical readers</h2>
{tz if zh_on else ''}{te if en_on else ''}
<p class='muted'>方法说明：四种方法（指数平滑、季节性 ARIMA、Theta、SimPrior）等权平均；区间来自该方法自己的回测误差。
与 Colab 笔记本 "Invoice Volume Simple Forecast" 用同一套代码，结果一致。</p>"""
    return page(body, "发票量预测报告 Invoice Volume Forecast Report")


def forecast_csv(ns) -> bytes:
    fc = ns["fc"][["month", "forecast", "lower95", "upper95"]].copy()
    fc.columns = ["月份 Month", "预测 Forecast", "95%下限 Low", "95%上限 High"]
    return ("\ufeff" + fc.to_csv(index=False)).encode("utf-8")


def compute(data_text, as_of, days, until, lang):
    ns, log = nb_engine.run(data_text, as_of, days, until, lang)
    meta = {"as_of": as_of, "lang": lang, "generated": dt.datetime.now().strftime("%Y-%m-%d %H:%M")}
    return ns, meta


# ------------------------------------------------------------------------------------------ server

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # keep the console quiet
        pass

    def _send(self, body, ctype="text/html; charset=utf-8", status=200, headers=None):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        LAST_SEEN[0] = time.time()
        path = urllib.parse.urlparse(self.path).path
        if path == "/":
            return self._send(form_page())
        if path == "/example":
            return self._send(form_page(example_data(), "2023-11-24", 60, "2024-12"))
        if path == "/quit":
            self._send(page("<h1>已退出 The app has stopped.</h1><p>可以关闭这个页面了。You can close this tab.</p>"))
            threading.Thread(target=lambda: (time.sleep(0.5), os._exit(0)), daemon=True).start()
            return None
        m = re.fullmatch(r"/download/([0-9a-f]{32})/(report\.html|forecast\.csv)", path)
        if m and m.group(1) in RESULTS:
            ns, meta = RESULTS[m.group(1)]
            stamp = meta["as_of"].replace("-", "")
            if m.group(2) == "report.html":
                return self._send(report_html(ns, meta), headers={
                    "Content-Disposition": f"attachment; filename=Invoice_Forecast_Report_{stamp}.html"})
            return self._send(forecast_csv(ns), "text/csv; charset=utf-8", headers={
                "Content-Disposition": f"attachment; filename=Invoice_Forecast_{stamp}.csv"})
        return self._send(page("<p>Not found</p>"), status=404)

    def do_POST(self):
        LAST_SEEN[0] = time.time()
        if urllib.parse.urlparse(self.path).path != "/run":
            return self._send(page("<p>Not found</p>"), status=404)
        n = int(self.headers.get("Content-Length", 0))
        q = urllib.parse.parse_qs(self.rfile.read(n).decode("utf-8"), keep_blank_values=True)
        g = lambda k, d="": (q.get(k) or [d])[0]  # noqa: E731
        data, as_of, until, lang = g("data"), g("as_of"), g("until"), g("lang", "both")
        try:
            days = int(g("days", "60") or 60)
        except ValueError:
            days = 60
        try:
            if not data.strip():
                raise ValueError("请先粘贴每月的发票张数。Please paste the monthly counts first.")
            ns, meta = compute(data, as_of or dt.date.today().isoformat(), days, until, lang)
        except Exception as e:  # show a friendly message instead of a stack trace
            msg = html.escape(str(e)) or html.escape(type(e).__name__)
            hint = ("<br><span class='muted'>常见原因：少于 24 个完整月份；中间缺了月份；月份不是 2026-01 这样的格式；"
                    "\"预测到哪个月\"早于最后一个完整月份。</span>")
            sys.stderr.write(traceback.format_exc())
            return self._send(form_page(data, as_of, days, until, lang, msg + hint))
        key = uuid.uuid4().hex
        RESULTS[key] = (ns, meta)
        toolbar = (f"<div class='noprint box'><a class='btn' href='/download/{key}/report.html'>下载报告 Download report (HTML)</a>"
                   f"<a class='btn' href='/download/{key}/forecast.csv'>下载预测表 Download table (CSV)</a>"
                   f"<button onclick='window.print()'>打印 / 存为 PDF Print or save as PDF</button>"
                   f"<a class='btn grey' href='/'>重新输入 New forecast</a>"
                   f"<a class='btn red' href='/quit'>退出 Quit</a></div>")
        return self._send(report_html(ns, meta, toolbar))


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def idle_watch():
    while True:
        time.sleep(60)
        if time.time() - LAST_SEEN[0] > IDLE_EXIT_SECONDS:
            os._exit(0)


def selftest(outdir: str) -> int:
    os.makedirs(outdir, exist_ok=True)
    t = time.time()
    ns, meta = compute(example_data(), "2023-11-24", 60, "2024-12", "both")
    rep = report_html(ns, meta)
    n_fig = rep.count("<figure>")
    if n_fig < 6:
        print(f"SELFTEST FAILED: only {n_fig} charts in the report")
        return 1
    with open(os.path.join(outdir, "report.html"), "w", encoding="utf-8") as fh:
        fh.write(rep)
    with open(os.path.join(outdir, "forecast.csv"), "wb") as fh:
        fh.write(forecast_csv(ns))
    tot = ns["fc"][ns["fc"]["month"].str[:4] == "2024"]["forecast"].sum()
    line = f"SELFTEST OK method={ns['BEST']} total2024={tot:.0f} charts={n_fig} seconds={time.time() - t:.1f}"
    print(line)
    with open(os.path.join(outdir, "selftest.txt"), "w", encoding="utf-8") as fh:
        fh.write(line + "\n")
    return 0


def _console_utf8():
    """Windows consoles default to a legacy code page; a windowed macOS app has no console at all."""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if stream is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
        elif hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        except Exception:
            pass


def main():
    _console_utf8()
    if len(sys.argv) >= 3 and sys.argv[1] == "--selftest":
        sys.exit(selftest(sys.argv[2]))
    port = free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print("=" * 60)
    print(APP_NAME)
    print(f"已在浏览器打开：{url}  （如果没有自动打开，请把这个地址复制到浏览器）")
    print(f"Opened in your browser: {url}")
    print("用完后在网页上点\"退出\"，或直接关闭这个窗口。 Press Quit on the page or close this window to stop.")
    print("=" * 60)
    threading.Thread(target=idle_watch, daemon=True).start()
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
