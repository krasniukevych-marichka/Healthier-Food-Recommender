# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 01 · Raw download
# MAGIC
# MAGIC Завантажує повний Parquet-дамп Open Food Facts з Hugging Face
# MAGIC у volume `bronze.raw/full/` 
# MAGIC
# MAGIC - Джерело: `huggingface.co/datasets/openfoodfacts/product-database` → `food.parquet`
# MAGIC - Ліцензія: ODbL
# MAGIC - Файл важить кілька ГБ, завантаження може тривати кілька хвилин
# MAGIC
# MAGIC
# MAGIC Передумова: виконано `00_setup`.

# COMMAND ----------

dbutils.widgets.removeAll()

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace", "Catalog")
dbutils.widgets.dropdown("force", "false", ["false", "true"], "Re-download")

CATALOG = dbutils.widgets.get("catalog").strip()
FORCE = dbutils.widgets.get("force") == "true"

SOURCE_URL = "https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet"
FILE_NAME = "food.parquet"
DST_DIR = f"/Volumes/{CATALOG}/bronze/raw/full"
DST = f"{DST_DIR}/{FILE_NAME}"
TMP = f"{DST}.part"

print(f"Source: {SOURCE_URL}")
print(f"Target: {DST}")
print(f"Force:  {FORCE}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Завантаження
# MAGIC Файл пишеться потоково в `.part`, і лише після успішного завершення перейменовується.
# MAGIC Так обірване завантаження не залишить «напівфайл» під справжньою назвою.

# COMMAND ----------

import os, time, requests, shutil

os.makedirs(DST_DIR, exist_ok=True)

def download(url: str, tmp: str, dst: str, retries: int = 3) -> int:
    for attempt in range(1, retries + 1):
        try:
            t0 = time.time()
            with requests.get(url, stream=True, allow_redirects=True, timeout=60) as r:
                r.raise_for_status()
                total = int(r.headers.get("Content-Length", 0))
                print(f"Спроба {attempt}: розмір за заголовком ≈ {total/1e9:.2f} GB")
                with open(tmp, "wb") as f:
                    shutil.copyfileobj(r.raw, f, length=16 * 1024 * 1024)
            size = os.path.getsize(tmp)
            if total and size != total:
                raise IOError(f"Отримано {size} байт, очікувалось {total}")
            dbutils.fs.mv(tmp, dst)  
            print(f"Готово за {(time.time()-t0)/60:.1f} хв, {size/1e9:.2f} GB")
            return size
        except Exception as e:
            print(f"Спроба {attempt} невдала: {e}")
            if os.path.exists(tmp):
                os.remove(tmp)
            if attempt == retries:
                raise
            time.sleep(10 * attempt)

if os.path.exists(DST) and not FORCE:
    size_bytes = os.path.getsize(DST)
    print(f"Файл уже є ({size_bytes/1e9:.2f} GB) — пропускаю завантаження. force=true, щоб оновити.")
    downloaded = False
else:
    size_bytes = download(SOURCE_URL, TMP, DST)
    downloaded = True

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Перевірка файлу
# MAGIC Якщо файл замалий (кілька КБ), найімовірніше, замість даних прийшла HTML-сторінка з помилкою.

# COMMAND ----------

assert size_bytes > 500 * 1024 * 1024, (
    f"Файл підозріло малий: {size_bytes/1e6:.1f} MB. Перевірте URL або доступ кластера до інтернету."
)

raw = spark.read.parquet(DST)
row_count = raw.count()
n_cols = len(raw.columns)

print(f"Рядків:  {row_count:,}")
print(f"Колонок: {n_cols}")

# ключові колонки, на які спираються наступні ноутбуки
required = ["code", "product_name", "countries_tags", "categories_tags",
            "nutriments", "nutriscore_grade", "ingredients_text", "last_modified_t"]
missing = [c for c in required if c not in raw.columns]
assert not missing, f"Немає очікуваних колонок: {missing}"
print("Ключові колонки на місці")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Журнал завантаження

# COMMAND ----------

from pyspark.sql import Row
from datetime import datetime

log = spark.createDataFrame([Row(
    source_type="full_dump",
    file_name=FILE_NAME,
    source_url=SOURCE_URL,
    file_path=DST,
    size_bytes=int(size_bytes),
    row_count=int(row_count),
    status="downloaded" if downloaded else "verified_existing",
    logged_at=datetime.utcnow(),
)])
log.write.mode("append").saveAsTable(f"{CATALOG}.bronze.ingest_log")

display(spark.table(f"{CATALOG}.bronze.ingest_log").orderBy("logged_at", ascending=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Перший погляд на дані

# COMMAND ----------

raw.printSchema()

# COMMAND ----------

display(raw.select("code", "product_name", "countries_tags", "categories_tags",
                   "nutriscore_grade", "nutrition_data_per").limit(20))