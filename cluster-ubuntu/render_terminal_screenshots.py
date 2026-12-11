#!/usr/bin/env python3
"""Render real command + real Spark MLlib logs as clean Ubuntu terminal screenshots."""
import html
import os
import pathlib
import subprocess
import sys
import tempfile


def render_terminal_png(chrome_bin: str, prompt_cmd: str, body_text: str, out_png: str, max_lines: int = 44):
    lines = body_text.splitlines()
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"... ({len(body_text.splitlines()) - max_lines} more lines)"]
    content = "\n".join(lines)
    height = max(360, min(1180, 125 + (len(lines) + 2) * 20))

    doc = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  body {{
    margin: 0; padding: 18px; background: #1e1e2e; color: #e6edf3;
    font-family: "DejaVu Sans Mono", "Liberation Mono", "Consolas", monospace;
    font-size: 13.5px; line-height: 1.42;
  }}
  .win {{
    background: #0d1117; border: 1px solid #30363d; border-radius: 8px;
    overflow: hidden; box-shadow: 0 8px 24px rgba(0,0,0,0.45);
  }}
  .bar {{
    background: #161b22; padding: 8px 14px; border-bottom: 1px solid #30363d;
    display: flex; align-items: center; gap: 8px; color: #8b949e; font-size: 12px;
  }}
  .dot {{ width: 11px; height: 11px; border-radius: 50%; display: inline-block; }}
  .r {{ background: #ff5f56; }} .y {{ background: #ffbd2e; }} .g {{ background: #27c93f; }}
  .title {{ margin-left: 8px; }}
  pre {{ margin: 0; padding: 14px 16px; white-space: pre-wrap; word-break: break-word; }}
  .prompt {{ color: #7ee787; font-weight: bold; }}
  .cmd {{ color: #79c0ff; font-weight: bold; }}
</style>
</head>
<body>
  <div class="win">
    <div class="bar">
      <span class="dot r"></span><span class="dot y"></span><span class="dot g"></span>
      <span class="title">sparkuser@spark-master: ~/Buoi05</span>
    </div>
    <pre><span class="prompt">sparkuser@spark-master:~$</span> <span class="cmd">{html.escape(prompt_cmd)}</span>
{html.escape(content)}</pre>
  </div>
</body>
</html>"""

    with tempfile.NamedTemporaryFile("w", suffix=".html", encoding="utf-8", delete=False) as tf:
        tf.write(doc)
        html_path = tf.name
    try:
        uri = pathlib.Path(html_path).resolve().as_uri()
        subprocess.run(
            [
                chrome_bin,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--hide-scrollbars",
                f"--window-size=1280,{height}",
                f"--screenshot={out_png}",
                uri,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        os.unlink(html_path)


def main():
    chrome_bin = sys.argv[1]
    res_dir = sys.argv[2]
    shot_dir = os.path.join(res_dir, "screenshots")
    os.makedirs(shot_dir, exist_ok=True)

    def read_txt(name):
        p = os.path.join(res_dir, name)
        return open(p, encoding="utf-8", errors="replace").read().strip() if os.path.exists(p) else ""

    specs = [
        ("thuchanh_cluster_setup.png", "start-master.sh && start-workers.sh && jps (spark-master, spark-worker1, spark-worker2)", read_txt("thuchanh_cluster_setup.txt")),
        ("thuchanh_notebook.png", "jupyter nbconvert --execute buoi05_mllib_cluster.ipynb (Muc C.3: 4 mo hinh + LR Z-score & One-Hot)", read_txt("thuchanh_notebook_summary.txt")),
        ("bt01_1.png", "BT01: spark.read.csv('amazon_metadata.csv') -> printSchema() & na.drop()", read_txt("bt01_output.txt")),
        ("bt02_1.png", "BT02: df.select('price', 'salesRank').describe().show() & summary().show()", read_txt("bt02_output.txt")),
        ("bt03_1.png", "BT03: Distinct categories/brand & Top 10 categories pho bien nhat", read_txt("bt03_output.txt")),
        ("bt04_1.png", "BT04: Giam xuong 5 danh muc pho bien nhat & so sanh Decision Tree", read_txt("bt04_output.txt")),
        ("bt05_1.png", "BT05: Khao sat maxDepth = 3, 5, 10 (Train vs Test Accuracy)", read_txt("bt05_output.txt")),
        ("bt06_1.png", "BT06: Accuracy, F1, WeightedPrecision, WeightedRecall (DT vs RF)", read_txt("bt06_output.txt")),
        ("bt07_1.png", "BT07: Ma tran nham lan pred_dt.groupBy('label', 'prediction').count()", read_txt("bt07_output.txt")),
        ("bt08_1.png", "BT08: Khao sat numTrees = 10, 20, 50 cua Random Forest", read_txt("bt08_output.txt")),
        ("bt09_1.png", "BT09: StandardScaler(withStd=True, withMean=False) voi Logistic Regression", read_txt("bt09_output.txt")),
        ("bt10_1.png", "BT10: Tinh on dinh Random Forest (numTrees=20) voi 3 seed (42, 7, 2024)", read_txt("bt10_output.txt")),
        ("bt11_1.png", "BT11: Thuc nghiem ro ri du lieu (fit toan bo df vs Pipeline tren train)", read_txt("bt11_output.txt")),
        ("bt12_1.png", "BT12: Phan loai nhi phan price >= median cho GBTClassifier & 3 mo hinh con lai", read_txt("bt12_output.txt")),
        ("bt13_1.png", "BT13: ParamGridBuilder + CrossValidator (numFolds=3) cho Random Forest", read_txt("bt13_output.txt")),
        ("bt14_1.png", "BT14: model_rf.featureImportances & thuc nghiem loai tung dac trung", read_txt("bt14_output.txt")),
        ("bt15_1.png", "BT15: So sanh thoi gian chay local[*] vs spark://spark-master:7077 (3 lan moi che do)", read_txt("bt15_output.txt")),
        ("bt16_1.png", "BT16: spark-submit --master 'local[*]' app.py (numTrees=50 va 100)", read_txt("bt16_output.txt")),
        ("bt17_1.png", "BT17: Luu mo hinh (bt17_save.py) & nap lai du doan 10 dong test (bt17_load.py)", read_txt("bt17_output.txt")),
        ("bt20_1.png", "BT20: Chay toan bo quy trinh tren cum Master-Worker (2 Worker)", read_txt("bt20_output.txt")),
        ("bt21_1.png", "BT21: Xu ly mat can bang lop bang weightCol='w' cho LogisticRegression", read_txt("bt21_output.txt")),
        ("bt22_1.png", "BT22: So sanh na.drop() vs Imputer(strategy='median')", read_txt("bt22_output.txt")),
        ("bt23_1.png", "BT23: Hoi quy du doan price (Baseline vs LinearRegression vs RandomForestRegressor)", read_txt("bt23_output.txt")),
        ("bt24_1.png", "BT24: Thi nghiem lap lai 5 seed (DT, RF, LR) - Mean +/- Std", read_txt("bt24_output.txt")),
    ]

    for fname, cmd, txt in specs:
        if txt.strip():
            render_terminal_png(chrome_bin, cmd, txt, os.path.join(shot_dir, fname))
            print(f"Rendered {fname}")


if __name__ == "__main__":
    main()
