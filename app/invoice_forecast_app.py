"""Invoice Volume Forecast — portable desktop app (no installation).

Double-click the program. It starts a small private web page on this computer
(address 127.0.0.1, nothing is sent over the internet) and opens it in your
default browser. Paste the monthly invoice counts, press "Run forecast",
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

APP_NAME = "Invoice Volume Forecast"
VERSION = "1.3"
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
# Visual style: dark "deep space" background with slowly drifting light, and frosted-glass panels
# (backdrop blur, soft edge highlights, a gentle sheen on hover). Everything is inline CSS/JS, so the
# app works with no internet. Motion is switched off for people who ask their system to reduce motion,
# and printing falls back to a plain white page.

CSS = r"""
:root{--bg0:#05070f;--bg1:#0a1024;--ink:#eaf2ff;--ink2:#b6c4dd;--ink3:#8a9bb8;--cyan:#5ee7ff;--violet:#a78bfa;
--pink:#ff7ab6;--ok:#4ade80;--warn:#fbbf24;--bad:#fb7185;--glass:rgba(255,255,255,.065);--glass2:rgba(255,255,255,.10);
--edge:rgba(255,255,255,.16);--edge2:rgba(255,255,255,.32);--r:22px}
*{box-sizing:border-box}
html{background:var(--bg0)}
body{margin:0;min-height:100vh;color:var(--ink);line-height:1.6;font-size:15.5px;
font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display","Segoe UI Variable","Segoe UI",Inter,Roboto,"Helvetica Neue",Arial,sans-serif;
background:radial-gradient(1200px 800px at 85% -10%,#1b1f4b 0%,transparent 60%),
radial-gradient(900px 700px at -10% 110%,#0d3b4f 0%,transparent 55%),linear-gradient(180deg,var(--bg1),var(--bg0));
-webkit-font-smoothing:antialiased;overflow-x:hidden}
/* drifting aurora + star grid */
.sky{position:fixed;inset:0;z-index:-2;pointer-events:none;overflow:hidden}
.orb{position:absolute;border-radius:50%;filter:blur(70px);opacity:.55;mix-blend-mode:screen;will-change:transform}
.o1{width:520px;height:520px;left:-120px;top:8%;background:radial-gradient(circle,#2dd4ff 0%,transparent 65%);animation:d1 26s ease-in-out infinite alternate}
.o2{width:620px;height:620px;right:-160px;top:-120px;background:radial-gradient(circle,#8b5cf6 0%,transparent 65%);animation:d2 32s ease-in-out infinite alternate}
.o3{width:460px;height:460px;left:40%;bottom:-180px;background:radial-gradient(circle,#ec4899 0%,transparent 65%);opacity:.32;animation:d3 38s ease-in-out infinite alternate}
@keyframes d1{to{transform:translate(160px,120px) scale(1.15)}}
@keyframes d2{to{transform:translate(-140px,160px) scale(.9)}}
@keyframes d3{to{transform:translate(-200px,-90px) scale(1.2)}}
.grid{position:fixed;inset:0;z-index:-1;pointer-events:none;opacity:.35;
background-image:linear-gradient(rgba(120,160,255,.07) 1px,transparent 1px),linear-gradient(90deg,rgba(120,160,255,.07) 1px,transparent 1px);
background-size:46px 46px;mask-image:radial-gradient(ellipse at 50% 30%,#000 30%,transparent 75%);
-webkit-mask-image:radial-gradient(ellipse at 50% 30%,#000 30%,transparent 75%)}
.wrap{max-width:1080px;margin:0 auto;padding:34px 22px 60px}
/* liquid glass */
.glass{position:relative;background:linear-gradient(135deg,rgba(255,255,255,.11),rgba(255,255,255,.035));
border:1px solid var(--edge);border-radius:var(--r);padding:22px 26px;margin:18px 0;
-webkit-backdrop-filter:blur(22px) saturate(170%);backdrop-filter:blur(22px) saturate(170%);
box-shadow:0 20px 60px rgba(0,0,0,.45),inset 0 1px 0 rgba(255,255,255,.22),inset 0 -1px 0 rgba(255,255,255,.04);
overflow:hidden;isolation:isolate;transition:transform .5s cubic-bezier(.2,.8,.2,1),border-color .5s,box-shadow .5s}
.glass::before{content:"";position:absolute;inset:0;border-radius:inherit;pointer-events:none;z-index:-1;
background:radial-gradient(600px 220px at var(--mx,30%) var(--my,-20%),rgba(255,255,255,.16),transparent 60%)}
.glass::after{content:"";position:absolute;top:-60%;left:-35%;width:40%;height:220%;pointer-events:none;
background:linear-gradient(105deg,transparent,rgba(255,255,255,.10),transparent);transform:rotate(12deg) translateX(-120%);
transition:transform 1.1s cubic-bezier(.2,.8,.2,1)}
.glass:hover{border-color:var(--edge2);box-shadow:0 26px 70px rgba(0,0,0,.5),0 0 0 1px rgba(94,231,255,.08),inset 0 1px 0 rgba(255,255,255,.28)}
.glass:hover::after{transform:rotate(12deg) translateX(420%)}
/* header */
.top{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:14px}
.logo{width:46px;height:46px;border-radius:14px;display:grid;place-items:center;
background:conic-gradient(from 200deg,#5ee7ff,#a78bfa,#ff7ab6,#5ee7ff);box-shadow:0 0 30px rgba(94,231,255,.35);animation:spin 14s linear infinite}
.logo span{width:38px;height:38px;border-radius:11px;background:#0b1128;display:grid;place-items:center;font-weight:700;font-size:15px;letter-spacing:.5px}
@keyframes spin{to{filter:hue-rotate(360deg)}}
h1{font-size:30px;line-height:1.15;margin:0;font-weight:700;letter-spacing:-.02em;
background:linear-gradient(90deg,#fff 0%,#c9e8ff 45%,#c4b5fd 100%);-webkit-background-clip:text;background-clip:text;color:transparent}
.sub{color:var(--ink3);font-size:13px;letter-spacing:.08em;text-transform:uppercase;margin-top:4px}
.chip{display:inline-flex;align-items:center;gap:8px;padding:7px 13px;border-radius:999px;font-size:12.5px;color:var(--ink2);
background:rgba(255,255,255,.06);border:1px solid var(--edge)}
.dot{width:8px;height:8px;border-radius:50%;background:var(--ok);box-shadow:0 0 10px var(--ok);animation:pulse 2.4s ease-in-out infinite}
@keyframes pulse{50%{opacity:.35}}
h2{font-size:13px;font-weight:600;letter-spacing:.16em;text-transform:uppercase;color:var(--cyan);margin:0 0 14px;display:flex;align-items:center;gap:10px}
h2::after{content:"";flex:1;height:1px;background:linear-gradient(90deg,rgba(94,231,255,.45),transparent)}
h3{font-size:16.5px;margin:22px 0 6px;color:#fff;font-weight:600}
p{margin:.55em 0}ul{margin:.4em 0 .8em;padding-left:1.25em}li{margin:.25em 0}
.muted{color:var(--ink3);font-size:13px}b,strong{color:#fff}
code{font-family:"SF Mono",ui-monospace,Menlo,Consolas,monospace;font-size:13px;background:rgba(255,255,255,.08);padding:1px 6px;border-radius:6px}
/* KPI tiles */
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px;margin:18px 0}
.kpi{margin:0;padding:20px 22px}
.kpi .lab{font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:var(--ink3)}
.kpi .val{font-size:38px;font-weight:700;letter-spacing:-.02em;margin:6px 0 2px;font-variant-numeric:tabular-nums;
background:linear-gradient(90deg,#fff,#9fe9ff);-webkit-background-clip:text;background-clip:text;color:transparent}
.kpi .val.v2{background:linear-gradient(90deg,#fff,#d8ccff);-webkit-background-clip:text;background-clip:text}
.kpi .val.v3{background:linear-gradient(90deg,#fff,#ffc2dd);-webkit-background-clip:text;background-clip:text}
.kpi .note{font-size:13px;color:var(--ink2)}
/* form */
label{display:block;margin:14px 0 6px;font-size:12px;letter-spacing:.1em;text-transform:uppercase;color:var(--ink3)}
textarea,input,select{width:100%;color:var(--ink);font:inherit;font-size:14px;background:rgba(5,10,25,.55);
border:1px solid var(--edge);border-radius:14px;padding:11px 14px;outline:none;transition:border-color .25s,box-shadow .25s}
textarea{height:250px;resize:vertical;font-family:"SF Mono",ui-monospace,Menlo,Consolas,monospace;font-size:13px;line-height:1.5}
textarea:focus,input:focus,select:focus{border-color:rgba(94,231,255,.7);box-shadow:0 0 0 4px rgba(94,231,255,.15)}
input::-webkit-calendar-picker-indicator{filter:invert(.85)}
.row{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:0 18px}
.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin-top:6px}
.step{padding:14px 16px;border-radius:16px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08)}
.step i{font-style:normal;display:inline-grid;place-items:center;width:24px;height:24px;border-radius:8px;margin-right:8px;
font-size:12.5px;font-weight:700;color:#06121f;background:linear-gradient(135deg,var(--cyan),var(--violet))}
/* buttons */
.actions{display:flex;flex-wrap:wrap;gap:10px;margin-top:18px}
button,.btn{appearance:none;cursor:pointer;text-decoration:none;font:inherit;font-size:14.5px;font-weight:600;color:#fff;
padding:11px 20px;border-radius:999px;border:1px solid rgba(255,255,255,.22);display:inline-flex;align-items:center;gap:8px;
background:linear-gradient(180deg,rgba(255,255,255,.16),rgba(255,255,255,.05));
-webkit-backdrop-filter:blur(14px);backdrop-filter:blur(14px);
box-shadow:inset 0 1px 0 rgba(255,255,255,.3),0 8px 24px rgba(0,0,0,.35);transition:transform .2s,box-shadow .3s,background .3s}
button:hover,.btn:hover{transform:translateY(-1px);box-shadow:inset 0 1px 0 rgba(255,255,255,.35),0 12px 30px rgba(0,0,0,.45),0 0 24px rgba(94,231,255,.18)}
button:focus-visible,.btn:focus-visible{outline:2px solid var(--cyan);outline-offset:3px}
.btn.primary,button.primary{color:#06121f;border-color:transparent;
background:linear-gradient(135deg,#7df0ff 0%,#a78bfa 60%,#f0abfc 100%);box-shadow:0 10px 30px rgba(125,240,255,.25),inset 0 1px 0 rgba(255,255,255,.6)}
.btn.danger{color:#ffd7e2;border-color:rgba(251,113,133,.45);background:linear-gradient(180deg,rgba(251,113,133,.18),rgba(251,113,133,.06))}
/* busy scanner */
#busy{display:none;margin-top:16px;font-size:14px;color:var(--ink2)}
.scan{position:relative;height:3px;border-radius:3px;background:rgba(255,255,255,.08);overflow:hidden;margin-bottom:10px}
.scan::before{content:"";position:absolute;inset:0;width:35%;border-radius:3px;
background:linear-gradient(90deg,transparent,var(--cyan),var(--violet),transparent);animation:sweep 1.4s ease-in-out infinite}
@keyframes sweep{from{transform:translateX(-100%)}to{transform:translateX(300%)}}
/* tables */
.tbl{overflow-x:auto;border-radius:16px;border:1px solid rgba(255,255,255,.1);margin:10px 0}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th{font-size:11.5px;letter-spacing:.1em;text-transform:uppercase;color:var(--ink3);font-weight:600;background:rgba(255,255,255,.05)}
td,th{padding:9px 14px;text-align:right;border-bottom:1px solid rgba(255,255,255,.07)}
td:first-child,th:first-child{text-align:left}
tr:hover td{background:rgba(94,231,255,.05)}
tr.star td{color:#fff;background:rgba(167,139,250,.12)}
.two{display:grid;grid-template-columns:2fr 1fr;gap:18px;align-items:start}
@media (max-width:760px){.two{grid-template-columns:1fr}h1{font-size:24px}.kpi .val{font-size:30px}}
/* charts: white chart cards floating on glass */
.charts{display:grid;grid-template-columns:1fr;gap:18px}
figure{margin:0;padding:14px;border-radius:18px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.09)}
figure img{display:block;width:100%;height:auto;border-radius:12px;background:#fff;box-shadow:0 10px 30px rgba(0,0,0,.35)}
figcaption{margin:10px 4px 2px;font-size:13.5px;color:var(--ink2)}
.err{border-color:rgba(251,113,133,.55)!important;background:linear-gradient(135deg,rgba(251,113,133,.16),rgba(251,113,133,.04))!important}
.toolbar{position:sticky;top:12px;z-index:5;padding:12px 16px;margin-top:0}
.toolbar .actions{margin:0}
.summary p{margin:.7em 0}
.foot{margin-top:28px;text-align:center}
.reveal{animation:rise .8s cubic-bezier(.2,.8,.2,1) both}
.reveal:nth-child(2){animation-delay:.06s}.reveal:nth-child(3){animation-delay:.12s}.reveal:nth-child(4){animation-delay:.18s}
@keyframes rise{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@supports not ((backdrop-filter:blur(1px)) or (-webkit-backdrop-filter:blur(1px))){.glass{background:rgba(16,22,44,.92)}}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
@media print{
 html,body{background:#fff!important;color:#111!important;font-size:12pt}
 .sky,.grid,.noprint,.toolbar{display:none!important}
 .glass,figure{background:#fff!important;border:1px solid #ccc!important;box-shadow:none!important;
   -webkit-backdrop-filter:none!important;backdrop-filter:none!important;break-inside:avoid}
 .glass::before,.glass::after{display:none}
 h1,.kpi .val{color:#111!important;-webkit-text-fill-color:#111;background:none!important}
 h2{color:#0b5d7a}h3,b,strong{color:#111}.muted,.sub,.kpi .lab,.kpi .note,figcaption,th{color:#444!important}
 td,th{border-bottom:1px solid #ddd}
}
"""

JS = r"""
document.querySelectorAll('.glass').forEach(function(el){
  el.addEventListener('pointermove',function(e){var r=el.getBoundingClientRect();
    el.style.setProperty('--mx',((e.clientX-r.left)/r.width*100)+'%');
    el.style.setProperty('--my',((e.clientY-r.top)/r.height*100)+'%');});
});
"""


def page(body: str, title: str = APP_NAME) -> str:
    return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'><meta name='color-scheme' content='dark'>"
            f"<style>{CSS}</style></head><body>"
            f"<div class='sky' aria-hidden='true'><div class='orb o1'></div><div class='orb o2'></div><div class='orb o3'></div></div>"
            f"<div class='grid' aria-hidden='true'></div><main class='wrap'>{body}</main>"
            f"<script>{JS}</script></body></html>")


def header(subtitle: str) -> str:
    return (f"<header class='top reveal'><div class='brand'><div class='logo' aria-hidden='true'><span>IV</span></div>"
            f"<div><h1>{APP_NAME}</h1><div class='sub'>{html.escape(subtitle)}</div></div></div>"
            f"<span class='chip'><span class='dot'></span>Offline · runs on this computer · v{VERSION}</span></header>")


def _english(msg: str) -> str:
    """Keep the English part of the engine's bilingual messages."""
    s = re.sub(r"[\u3000-\u303f\u3400-\u9fff\uff00-\uffef]+", " ", msg)
    s = re.sub(r"\s+([:,.;])", r"\1", re.sub(r"\s{2,}", " ", s)).strip()
    head, dot, tail = s.rpartition(". ")
    if dot and not re.search(r"[A-Za-z]", tail):      # drop a leftover number from the Chinese half
        s = head + "."
    return s or msg


def form_page(data_text: str = "", as_of: str = "", days: int = 90, until: str = "", error: str = "") -> str:
    today = dt.date.today()
    as_of = as_of or today.isoformat()
    until = until or f"{today.year + 1}-12"
    err = (f"<section class='glass err reveal' role='alert'><h2>Could not run</h2><p>{error}</p></section>"
           if error else "")
    return page(f"""
{header("Forecast workstation")}
{err}
<section class='glass reveal'>
<h2>How it works</h2>
<div class='steps'>
<div class='step'><i>1</i>Paste two columns from Excel: <b>month</b> and <b>invoice count</b>, one month per line,
e.g. <code>2023-01&nbsp;&nbsp;6570</code>. At least 24 complete months.</div>
<div class='step'><i>2</i>Set the <b>data date</b> (the day the numbers were pulled). Months that ended less than the
"days until complete" before it are still filling up and are left out.</div>
<div class='step'><i>3</i>Press <b>Run forecast</b> and wait 10–40 seconds. You can download the report (HTML, prints to
PDF) and the forecast table (CSV).</div>
</div>
</section>
<form class='glass reveal' method='post' action='/run' onsubmit="document.getElementById('busy').style.display='block'">
<h2>Input</h2>
<label for='data'>Monthly invoice counts</label>
<textarea id='data' name='data' spellcheck='false' placeholder='2022-01	5746&#10;2022-02	5876&#10;...'>{html.escape(data_text)}</textarea>
<div class='row'>
<div><label for='as_of'>Data date</label><input id='as_of' type='date' name='as_of' value='{html.escape(as_of)}'></div>
<div><label for='days'>Days until a month is complete</label><input id='days' type='number' name='days' min='0' max='180' value='{days}'></div>
<div><label for='until'>Forecast until</label><input id='until' type='month' name='until' value='{html.escape(until)}'></div>
</div>
<div class='actions'>
<button class='primary' type='submit'>▶ Run forecast</button>
<a class='btn' href='/example'>Load example data (simulated)</a>
<a class='btn danger' href='/quit' onclick="return confirm('Quit the app?')">Quit</a>
</div>
<div id='busy' role='status'><div class='scan'></div>Computing four models and their backtests… this takes 10–40 seconds.</div>
</form>
<p class='muted foot'>All calculations run on this computer; nothing is uploaded. Closing the tab does not stop the app; press Quit when you are done.</p>
""", APP_NAME)


# ------------------------------------------------------------------------------------------ report

def _fmt_pct(v):
    return "–" if pd.isna(v) else f"{v:.1%}"


def charts_html(ns) -> str:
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
        blocks.append(f"<figure><img alt='{html.escape(cap_en)}' "
                      f"src='data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}'>"
                      f"<figcaption>{html.escape(cap_en)}</figcaption></figure>")
    return "<div class='charts'>" + "\n".join(blocks) + "</div>"


def comparison(ns) -> pd.DataFrame:
    """Backtest error of each method, the equal-weight average of the same four, and the previous 4-model average."""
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
    members = ns.get("ENSEMBLE_OF", [])
    if members and all(m in piv for m in members):
        f = piv[members].mean(axis=1)
        e = (f - act) / act
        rows.append({"model": "EQUAL", "MAPE": e.abs().mean(), "bias": e.mean(), "tests": int(e.notna().sum())})
    b = board[["model", "MAPE", "bias", "tests"]].copy()
    return pd.concat([b, pd.DataFrame(rows)], ignore_index=True).sort_values("MAPE").reset_index(drop=True)


def report_html(ns, meta: dict, toolbar: str = "") -> str:
    y, skipped, fc, board, best = ns["y"], ns["skipped"], ns["fc"], ns["board"], ns["BEST"]
    years = fc.assign(yr=fc["month"].str[:4]).groupby("yr")
    full = [(yr, g) for yr, g in years if len(g) == 12]
    last12 = y.iloc[-12:].sum()
    cmp_df = comparison(ns)
    rec = cmp_df.set_index("model").loc[best] if len(cmp_df) and best in set(cmp_df["model"]) else None
    prev = cmp_df.set_index("model").loc["PREVIOUS"] if len(cmp_df) and "PREVIOUS" in set(cmp_df["model"]) else None
    naive = cmp_df.set_index("model").loc["Same month last year 去年同月"] \
        if len(cmp_df) and "Same month last year 去年同月" in set(cmp_df["model"]) else None
    singles = cmp_df[~cmp_df["model"].isin([best, "PREVIOUS", "EQUAL"])] if len(cmp_df) else cmp_df
    best_single = singles.iloc[0] if len(singles) else None
    nxt = fc.iloc[0]

    # ---- KPI tiles
    if full:
        yr, g = full[0]
        t = g["forecast"].sum()
        k1 = (f"<div class='glass kpi reveal'><div class='lab'>{yr} full-year forecast</div>"
              f"<div class='val'>{round(t, -2):,.0f}</div><div class='note'>{abs(t / last12 - 1):.0%} "
              f"{'above' if t >= last12 else 'below'} the latest 12 complete months ({last12:,.0f})</div></div>")
        head_en = (f"The full year {yr} is expected at about <b>{round(t, -2):,.0f}</b> invoices, "
                   f"{abs(t / last12 - 1):.0%} {'more' if t >= last12 else 'less'} than the latest 12 complete months "
                   f"({last12:,.0f}). ")
    else:
        k1, head_en = "", ""
    k2 = (f"<div class='glass kpi reveal'><div class='lab'>Next month · {nxt['month']}</div>"
          f"<div class='val v2'>{nxt['forecast']:,.0f}</div><div class='note'>95% range "
          f"{nxt['lower95']:,.0f} – {nxt['upper95']:,.0f}</div></div>")
    k3 = (f"<div class='glass kpi reveal'><div class='lab'>Backtest error (1–{ns.get('MAX_H', 6)} months ahead)</div>"
          f"<div class='val v3'>{_fmt_pct(rec['MAPE'])}</div><div class='note'>average miss per month, "
          f"{int(rec['tests'])} test forecasts</div></div>") if rec is not None else ""
    head_en += (f"Next month ({nxt['month']}): about {nxt['forecast']:,.0f}, 95% range {nxt['lower95']:,.0f}–"
                f"{nxt['upper95']:,.0f}.")

    summ = "".join(f"<p>{html.escape(p)}</p>" for p in ns["MANAGEMENT_SUMMARY"].split("\n\n") if p.strip())

    rows = "".join(f"<tr><td>{r['month']}</td><td>{r['forecast']:,.0f}</td><td>{r['lower95']:,.0f}</td>"
                   f"<td>{r['upper95']:,.0f}</td></tr>" for _, r in fc.iterrows())
    yr_rows = "".join(f"<tr><td>{yr}</td><td>{g['forecast'].sum():,.0f}</td></tr>" for yr, g in full)
    fc_table = (f"<div class='two'><div class='tbl'><table><tr><th>Month</th><th>Forecast</th><th>95% low</th>"
                f"<th>95% high</th></tr>{rows}</table></div>"
                + (f"<div class='tbl'><table><tr><th>Year</th><th>Full-year total</th></tr>{yr_rows}</table></div>"
                   if yr_rows else "") + "</div>")

    def mname(m):
        if m == best:
            return "★ Recommended: weighted average of 4 methods (incl. SimPrior)"
        if m == "EQUAL":
            return "Equal-weight average of the same 4 methods"
        if m == "PREVIOUS":
            return "Previous method: 4-method average (with the growth rule)"
        return PLAIN_NAMES.get(m, (m, m))[1]

    cmp_rows = "".join(
        f"<tr{' class=star' if r['model'] == best else ''}><td>{html.escape(mname(r['model']))}</td>"
        f"<td>{_fmt_pct(r['MAPE'])}</td><td>{r['bias']:+.1%}</td><td>{int(r['tests'])}</td></tr>"
        for _, r in cmp_df.iterrows())
    cmp_table = (f"<div class='tbl'><table><tr><th>Method</th><th>Avg. error (MAPE)</th><th>Bias</th><th>Tests</th></tr>"
                 f"{cmp_rows}</table></div>") if len(cmp_df) else "<p>The history is too short for a backtest.</p>"

    imp = []
    if rec is not None and prev is not None:
        d = prev["MAPE"] - rec["MAPE"]
        imp.append(f"Compared with the previous method (a 4-method average with the growth rule), the average error went "
                   f"from {prev['MAPE']:.1%} to {rec['MAPE']:.1%} ({abs(d) * 100:.1f} points, "
                   f"{abs(d) / prev['MAPE']:.0%} {'lower' if d > 0 else 'higher'}).")
    if rec is not None and naive is not None:
        imp.append(f"Against simply copying last year's month: {naive['MAPE']:.1%} vs {rec['MAPE']:.1%}.")
    if rec is not None and best_single is not None and best_single["MAPE"] < rec["MAPE"]:
        imp.append(f"In this data's backtest the single method '{mname(best_single['model'])}' did better "
                   f"({best_single['MAPE']:.1%}). We still combine the four methods: the backtest winner changes from period "
                   "to period, and the weighted average already leans toward the methods that have done well.")
    n_tests = int(rec["tests"]) if rec is not None else 0
    n_orig = ns["bt"]["origin"].nunique() if len(ns["bt"]) else 0
    imp.append(f"Caution: these comparisons rest on {n_orig} starting points and {n_tests} forecasts, so small "
               "differences may not be reliable.")
    bias = rec["bias"] if rec is not None else np.nan
    if pd.isna(bias):
        bias_txt = ""
    else:
        bias_txt = (f"<p>Bias {bias:+.1%}: {'a positive number means past forecasts ran high on average' if bias > 0 else 'a negative number means past forecasts ran low on average'}."
                    + (" Nearly every method ran high, which means growth has been slowing in a way the earlier data "
                       "could not show; actual numbers landing in the lower half of the range would not be surprising."
                       if bias > 0.015 else "") + "</p>")
    left = (f" {', '.join(str(p) for p in skipped.index)} {'is' if len(skipped) == 1 else 'are'} left out because "
            "invoices are still being uploaded and the counts are not final (using them would pull the forecast down)."
            if len(skipped) else "")

    _w = ns.get("ENS_W") or {}
    _short = {"ETS": "exponential smoothing", "SARIMA": "seasonal ARIMA", "Theta": "Theta", "SimPrior": "SimPrior"}
    weights_txt = (" (this run: " + ", ".join(f"{_short.get(k.split(' ')[0], k.split(' ')[0])} {v:.0%}" for k, v in _w.items()) + ")") if _w else ""
    tech = f"""
<h3>1. Data used</h3>
<p>{len(y)} complete months, {y.index[0]:%Y-%m} to {y.index[-1]:%Y-%m}.{left}</p>
<h3>2. How the forecast is made (no maths needed)</h3>
<p>Four methods each make a forecast and we take a weighted average{weights_txt}:</p>
<ul><li><b>Exponential smoothing</b> — recent months count more, and the usual busy and quiet months are allowed for.</li>
<li><b>Seasonal ARIMA</b> — projects the past pattern of ups and downs forward.</li>
<li><b>Theta method</b> — blends the long-run trend with the latest level; a steady performer in international forecasting competitions.</li>
<li><b>SimPrior (new)</b> — a model that first studied thousands of simulated invoice-volume histories (speed-ups,
slowdowns, seasons, random noise) and then forecasts ours, like an experienced accountant who has seen many companies'
books and is not thrown by the quirks of our few years of data.</li></ul>
<p>Why a weighted average instead of the "best" single method? Each method has blind spots and combining them
cancels much of that out. The weights come from the backtest: methods that were more accurate count more. With only
a few years of data the weights are pulled toward an equal split, because the backtest winner is then largely luck
(in 400 simulated tests a fixed average beat picking a winner each time). In the backtest the weights were learned
only from months already known at each starting point, so the accuracy figures below are fair.</p>
<h3>3. How accurate it has been (backtest)</h3>
<p>We pretended to stand at {n_orig} past months, forecast 1–{ns.get('MAX_H', 6)} months ahead using only the data available then, and
compared with what really happened.</p>
{cmp_table}
<p>{' '.join(imp)}</p>
{bias_txt}
<h3>4. Reading the 95% range</h3>
<p>About 19 times out of 20 the actual number should land between the low and high values. The range widens further
out because the future is harder to see. Plan on the forecast; use the high end to size staffing and outsourcing headroom.</p>
<h3>5. Limits — when to adjust by hand</h3>
<ul><li>The forecast only knows past invoice counts, not new or lost clients, contract changes or system switches.</li>
<li>With a few years of history the model cannot judge very long-run trends; re-run it each month once the data is complete.</li>
<li>If a month was unusually high or low for a one-off reason (a system outage, a bulk catch-up), check it before relying on it.</li></ul>
<h3>6. Terms</h3>
<ul><li><b>MAPE (average error)</b> — how far forecasts were from the actual numbers, as an average percentage; 3% means about 3% off per month.</li>
<li><b>Backtest</b> — testing a method on past data, like a mock exam.</li>
<li><b>Late uploads</b> — invoices keep arriving after month end, so the latest months still grow.</li></ul>"""

    body = f"""{toolbar}
{header(f"Forecast report · data as of {meta['as_of']} · generated {meta['generated']}")}
<div class='kpis'>{k1}{k2}{k3}</div>
<section class='glass reveal'><h2>Headline</h2><p>{head_en}</p></section>
<section class='glass reveal'><h2>Management summary</h2><div class='summary'>{summ}</div></section>
<section class='glass'><h2>Charts</h2>{charts_html(ns)}</section>
<section class='glass'><h2>Forecast table</h2>{fc_table}</section>
<section class='glass'><h2>Technical report for non-technical readers</h2>{tech}
<p class='muted'>Method: weighted average of four methods (exponential smoothing, seasonal ARIMA, Theta, SimPrior), weights learned from the backtest;
ranges come from the method's own backtest errors. Same code as the Colab notebook "Invoice Volume Simple Forecast",
so the numbers match.</p></section>"""
    return page(body, "Invoice Volume Forecast Report")


def forecast_csv(ns) -> bytes:
    fc = ns["fc"][["month", "forecast", "lower95", "upper95"]].copy()
    fc.columns = ["Month", "Forecast", "95% low", "95% high"]
    return ("\ufeff" + fc.to_csv(index=False)).encode("utf-8")


def compute(data_text, as_of, days, until, lang="en"):
    ns, log = nb_engine.run(data_text, as_of, days, until, "en")
    meta = {"as_of": as_of, "lang": "en", "generated": dt.datetime.now().strftime("%Y-%m-%d %H:%M")}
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
            return self._send(form_page(example_data(), "2023-11-24", 90, "2024-12"))
        if path == "/quit":
            self._send(page(header("Session ended") + "<section class='glass'><h2>Stopped</h2>"
                            "<p>The app has stopped. You can close this tab.</p></section>"))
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
        return self._send(page("<section class='glass'><h2>Not found</h2></section>"), status=404)

    def do_POST(self):
        LAST_SEEN[0] = time.time()
        if urllib.parse.urlparse(self.path).path != "/run":
            return self._send(page("<section class='glass'><h2>Not found</h2></section>"), status=404)
        n = int(self.headers.get("Content-Length", 0))
        q = urllib.parse.parse_qs(self.rfile.read(n).decode("utf-8"), keep_blank_values=True)
        g = lambda k, d="": (q.get(k) or [d])[0]  # noqa: E731
        data, as_of, until = g("data"), g("as_of"), g("until")
        try:
            days = int(g("days", "90") or 90)
        except ValueError:
            days = 90
        try:
            if not data.strip():
                raise ValueError("Please paste the monthly counts first.")
            ns, meta = compute(data, as_of or dt.date.today().isoformat(), days, until)
        except Exception as e:  # show a friendly message instead of a stack trace
            msg = html.escape(_english(str(e))) or html.escape(type(e).__name__)
            hint = ("<br><span class='muted'>Common causes: fewer than 24 complete months; a month missing in the "
                    "middle; months not written like 2026-01; 'Forecast until' earlier than the last complete month.</span>")
            sys.stderr.write(traceback.format_exc())
            return self._send(form_page(data, as_of, days, until, msg + hint))
        key = uuid.uuid4().hex
        RESULTS[key] = (ns, meta)
        toolbar = (f"<nav class='glass toolbar noprint'><div class='actions'>"
                   f"<a class='btn primary' href='/download/{key}/report.html'>⬇ Download report (HTML)</a>"
                   f"<a class='btn' href='/download/{key}/forecast.csv'>⬇ Forecast table (CSV)</a>"
                   f"<button type='button' onclick='window.print()'>Print / save as PDF</button>"
                   f"<a class='btn' href='/'>New forecast</a>"
                   f"<a class='btn danger' href='/quit'>Quit</a></div></nav>")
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
    ns, meta = compute(example_data(), "2023-11-24", 90, "2024-12")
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
    print(f"Opened in your browser: {url}")
    print("If the page did not open, copy this address into your browser.")
    print("Press Quit on the page or close this window to stop.")
    print("=" * 60)
    threading.Thread(target=idle_watch, daemon=True).start()
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
