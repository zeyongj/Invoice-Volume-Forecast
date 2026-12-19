发票量预测 Invoice Volume Forecast —— 免安装版 / portable app
================================================================

【中文】
不用安装，解压后双击即可使用。所有计算都在你自己的电脑上完成，数据不会上传。

Windows：
  1. 右键压缩包 → "全部解压缩"。（不要在压缩包里直接双击运行。）
  2. 打开解压出来的 InvoiceForecast 文件夹，双击 InvoiceForecast.exe。
  3. 第一次打开时 Windows 可能提示"Windows 已保护你的电脑"：点"更多信息"→"仍要运行"。
     这是因为这个小程序没有向微软购买签名证书，不是病毒提示。
  4. 会出现一个黑色窗口（不要关），并自动在浏览器里打开操作页面。
     第一次启动需要 10 到 30 秒。

Mac：
  1. 双击压缩包解压，把 InvoiceForecast.app 拖到"应用程序"或桌面。
  2. 第一次打开：右键（或按住 Control 点按）InvoiceForecast.app → "打开" → 再点"打开"。
     如果提示"无法验证开发者"或"Apple 无法验证"，打开"系统设置 → 隐私与安全性"，
     在下方找到 InvoiceForecast，点"仍要打开"。
     （有 M1/M2/M3/M4 芯片的 Mac 用 AppleSilicon 版；较老的 Intel 芯片 Mac 用 Intel 版。）
  3. 程序会自动在浏览器里打开操作页面。第一次启动需要 10 到 30 秒。

使用：
  1. 从 Excel 复制两列（月份、发票张数）粘贴到框里，每行一个月，例如 2023-01  6570。
  2. 填 "Data date"（取数日期），点 "Run forecast"（开始预测），等 10 到 40 秒。网页是英文界面。
  3. 结果页有 6 张图（全貌、逐年对比、每年合计、明年每月、回测准确度、预测回看），每张下面有英文说明。
     可以点 "Download report" 下载报告（HTML 文件，图都在里面，用浏览器打开，可以打印或另存为 PDF）和 "Forecast table (CSV)" 下载预测表（Excel 能打开）。
  4. 用完点页面上的 "Quit" 退出。（Windows 也可以直接关掉黑色窗口。）

结果和 Colab 笔记本 "Invoice Volume Simple Forecast" 一致（同一套代码）。

【English】
No installation. Unzip and double-click. Everything runs on your own computer; nothing is uploaded.

Windows: extract the zip, open the InvoiceForecast folder and double-click InvoiceForecast.exe. If Windows shows
"Windows protected your PC", click "More info" → "Run anyway" (the app is not code-signed). Keep the black window open.

Mac: unzip, then right-click InvoiceForecast.app → Open → Open. If macOS says it cannot verify the app, go to
System Settings → Privacy & Security and click "Open Anyway". Use the AppleSilicon build on M-series Macs and the
Intel build on older Macs.

The app opens a page in your browser. Paste the monthly counts, set the data date, press Run forecast, then read the six charts
(each with a caption) and download the report (HTML with the charts; print or save as PDF) and the forecast table (CSV). Press Quit when done.
