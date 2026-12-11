#!/usr/bin/env bash
set -euo pipefail

export JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
export SPARK_HOME=/opt/spark
export PYSPARK_PYTHON=python3
export PYSPARK_DRIVER_PYTHON=python3
export PATH=$JAVA_HOME/bin:$SPARK_HOME/bin:$SPARK_HOME/sbin:$PATH

PHASE="${1:-bootstrap}"
RES="/workspace/results_cluster"
CSV_DIR="$RES/csv"
SCR="/workspace/cluster-ubuntu/scripts"
mkdir -p "$RES" "$CSV_DIR" "$RES/screenshots"

bootstrap_cluster() {
  echo "=== [BOOTSTRAP] Starting Spark Standalone Master + 2 Workers ==="
  start-master.sh
  start-workers.sh
  for i in $(seq 1 30); do
    alive=$(curl -sf http://spark-master:8080/json/ 2>/dev/null | python3 -c "import sys,json; d=json.load(sys.stdin); print(len([w for w in d.get('workers',[]) if w.get('state')=='ALIVE']))" 2>/dev/null || echo 0)
    [ "$alive" = "2" ] && break
    sleep 1
  done
  {
    echo "$ jps (spark-master, spark-worker1, spark-worker2)"
    for h in spark-master spark-worker1 spark-worker2; do
      echo "--- $h ---"
      ssh -n "$h" /usr/lib/jvm/java-11-openjdk-amd64/bin/jps
    done
    echo ""
    echo "$ ls -lh /opt/spark/data/amazon_metadata*.csv (on master & workers)"
    for h in spark-master spark-worker1 spark-worker2; do
      echo "--- $h ---"
      ssh -n "$h" ls -lh /opt/spark/data/amazon_metadata.csv 2>/dev/null || true
    done
  } > "$RES/thuchanh_cluster_setup.txt" 2>&1
  cat "$RES/thuchanh_cluster_setup.txt"
}

run_main_and_bt01_bt10() {
  bash /workspace/data/download_amazon.sh | tee "$RES/data_prep.txt"
  {
    echo ""
    echo "$ ls -lh /opt/spark/data/amazon_metadata.csv (on master & workers)"
    for h in spark-master spark-worker1 spark-worker2; do
      echo "--- $h ---"
      ssh -n "$h" ls -lh /opt/spark/data/amazon_metadata.csv 2>/dev/null || true
    done
  } >> "$RES/thuchanh_cluster_setup.txt"

  echo "=== [MAIN LAB] Building and executing Jupyter Notebook on Spark Cluster ==="
  python3 /workspace/amazon_lab/make_notebook.py /tmp/buoi05_mllib_cluster.ipynb
  jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=600 \
    --output-dir "$RES" --output buoi05_mllib_cluster_executed.ipynb \
    /tmp/buoi05_mllib_cluster.ipynb

  echo "=== [MAIN LAB & BT16] Running app.py (local[*]) for numTrees=50 and numTrees=100 ==="
  {
    echo "=== Muc C.4 & BT16: Chay app.py o che do local[*] voi numTrees=50 va 100 ==="
    echo "$ NUM_TREES=50 spark-submit --master 'local[*]' /workspace/amazon_lab/app.py"
    AMAZON_CSV=/opt/spark/data/amazon_metadata.csv NUM_TREES=50 \
      spark-submit --master "local[*]" --driver-memory 4g /workspace/amazon_lab/app.py
    echo ""
    echo "$ NUM_TREES=100 spark-submit --master 'local[*]' /workspace/amazon_lab/app.py"
    AMAZON_CSV=/opt/spark/data/amazon_metadata.csv NUM_TREES=100 \
      spark-submit --master "local[*]" --driver-memory 4g /workspace/amazon_lab/app.py
  } > "$RES/bt16_output.txt" 2>&1
  cat "$RES/bt16_output.txt"

  echo "=== [BT01-BT10] Running Basic Exercises ==="
  python3 "$SCR/run_bt01_bt10.py" "$RES"
}

run_bt11_bt18() {
  bash /workspace/data/download_amazon.sh >/dev/null
  echo "=== [BT11-BT14] Running Advanced Exercises ==="
  python3 "$SCR/run_bt11_bt14.py" "$RES"

  echo "=== [BT17] Save and Load RandomForest Model in two separate programs ==="
  {
    echo "$ spark-submit --master 'local[*]' bt17_save.py /tmp/rf_model /tmp/bt17_test_df"
    spark-submit --master "local[*]" --driver-memory 3g "$SCR/bt17_save.py" /tmp/rf_model /tmp/bt17_test_df
    echo ""
    echo "$ ls -lh /tmp/rf_model"
    ls -lh /tmp/rf_model
    echo ""
    echo "$ spark-submit --master 'local[*]' bt17_load.py /tmp/rf_model /tmp/bt17_test_df"
    spark-submit --master "local[*]" --driver-memory 2g "$SCR/bt17_load.py" /tmp/rf_model /tmp/bt17_test_df
  } > "$RES/bt17_output.txt" 2>&1
  cat "$RES/bt17_output.txt"
}

run_part3() {
  bash /workspace/data/download_amazon.sh >/dev/null
  echo "=== [BT15] Local vs Cluster benchmark (3 trials each) ==="
  python3 "$SCR/run_bt15_bench.py" "$RES"

  echo "=== [BT21-BT24] Class weighting, Median Imputer, Price Regression, 5-seed experiment ==="
  python3 "$SCR/run_bt21_bt24.py" "$RES"
}

case "$PHASE" in
  bootstrap) bootstrap_cluster ;;
  part1) run_main_and_bt01_bt10 ;;
  part2) run_bt11_bt18 ;;
  part3) run_part3 ;;
  *) echo "Unknown phase: $PHASE"; exit 1 ;;
esac
