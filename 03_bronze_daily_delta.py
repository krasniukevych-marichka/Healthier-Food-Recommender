# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 04 · Bronze: щоденні дельти
# MAGIC
# MAGIC Open Food Facts щодня публікує файли змін (дельти) за останні 14 днів. Список — у
# MAGIC `https://static.openfoodfacts.org/data/delta/index.txt`, кожен файл — `https://static.openfoodfacts.org/data/delta/<назва>`.
# MAGIC Назва файлу містить UNIX-час першої й останньої зміни. Формат — JSONL (gzip), схема MongoDB, а не Parquet.
# MAGIC
# MAGIC **Що робить ноутбук:**
# MAGIC 1. Читає `index.txt` і знаходить файли, яких ще немає в `bronze.ingest_log` зі статусом `loaded`.
# MAGIC 2. Завантажує їх у volume `bronze/raw/delta/`.
# MAGIC 3. Перетворює JSONL у схему bronze (лише колонки, які використовує silver).
# MAGIC 4. `MERGE` у `bronze.products` по `code`:
# MAGIC    - продукт новий і в межах проєкту → **INSERT**;
# MAGIC    - продукт є і дельта новіша → **UPDATE**;
# MAGIC    - продукт є, але після зміни вийшов за межі проєкту (змінили країну чи категорію) → **DELETE**.
# MAGIC 5. Записує файли в журнал.
# MAGIC
# MAGIC **Обмеження:** дельти не містять видалених з OFF продуктів — вони лишаються в bronze до наступного
# MAGIC повного перезавантаження (`01_raw_download` з `force=true` + `03_bronze`).

# COMMAND ----------

# MAGIC %run ./config

# COMMAND ----------

import os, shutil, requests
from datetime import datetime
from delta.tables import DeltaTable
from pyspark.sql import types as T

DELTA_BASE_URL = "https://static.openfoodfacts.org/data/delta"
os.makedirs(RAW_DELTA_DIR, exist_ok=True)

HTTP = requests.Session()
HTTP.headers.update({"User-Agent": "SOVM-HealthierChoice/1.0 (student project)"})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Які файли нові

# COMMAND ----------

resp = HTTP.get(f"{DELTA_BASE_URL}/index.txt", timeout=60)
resp.raise_for_status()
available = sorted(l.strip() for l in resp.text.splitlines() if l.strip())

loaded = {r.file_name for r in spark.table(INGEST_LOG_TABLE)
          .filter("source_type = 'daily_delta' AND status = 'loaded'")
          .select("file_name").collect()}

new_files = [f for f in available if f not in loaded]
print(f"Доступно в OFF: {len(available)}, уже завантажено: {len(loaded & set(available))}, нових: {len(new_files)}")
for f in new_files:
    print("  ", f)

if not new_files:
    dbutils.notebook.exit("Нових дельт немає")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Завантаження у volume

# COMMAND ----------

def log(rows):
    spark.createDataFrame(rows, spark.table(INGEST_LOG_TABLE).schema) \
         .write.mode("append").saveAsTable(INGEST_LOG_TABLE)

paths = []
for fname in new_files:
    dst = f"{RAW_DELTA_DIR}/{fname}"
    url = f"{DELTA_BASE_URL}/{fname}"
    if not os.path.exists(dst):
        tmp = dst + ".part"
        with HTTP.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                shutil.copyfileobj(r.raw, f, length=8 * 1024 * 1024)
        dbutils.fs.mv(tmp, dst)
    size = os.path.getsize(dst)
    print(f"{fname}: {size / 1e6:.1f} MB")
    paths.append(dst)

log([("daily_delta", f, f"{DELTA_BASE_URL}/{f}", f"{RAW_DELTA_DIR}/{f}",
      os.path.getsize(f"{RAW_DELTA_DIR}/{f}"), None, "downloaded", datetime.utcnow())
     for f in new_files])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. JSONL → схема bronze
# MAGIC
# MAGIC Читаємо лише потрібні поля з явною схемою: так не залежимо від сотень полів, які Spark
# MAGIC намагався б вивести сам. `nutriments` у JSONL — це об'єкт з ключами на зразок `sugars_100g`,
# MAGIC `sugars_unit`, тому читаємо його як `map<string,string>` і збираємо в масив структур, як у Parquet-дампі.

# COMMAND ----------

DELTA_READ_SCHEMA = T.StructType([
    T.StructField("code", T.StringType()),
    T.StructField("product_name", T.StringType()),
    T.StructField("brands", T.StringType()),
    T.StructField("quantity", T.StringType()),
    T.StructField("ingredients_text", T.StringType()),
    T.StructField("countries_tags", T.ArrayType(T.StringType())),
    T.StructField("categories_tags", T.ArrayType(T.StringType())),
    T.StructField("compared_to_category", T.StringType()),
    T.StructField("nutriscore_grade", T.StringType()),
    T.StructField("nutriscore_score", T.StringType()),
    T.StructField("nova_group", T.StringType()),
    T.StructField("nutrition_data_per", T.StringType()),
    T.StructField("obsolete", T.StringType()),
    T.StructField("completeness", T.StringType()),
    T.StructField("data_quality_errors_tags", T.ArrayType(T.StringType())),
    T.StructField("last_modified_t", T.StringType()),
    T.StructField("nutriments", T.MapType(T.StringType(), T.StringType())),
])

d = spark.read.schema(DELTA_READ_SCHEMA).json(paths)
n_delta_rows = d.count()
print(f"Рядків у нових дельтах: {n_delta_rows:,}")

# COMMAND ----------

# Перевірка, що поля прочиталися (якщо OFF змінить формат — тут буде видно)
display(d.agg(*[F.round(F.avg(F.col(c).isNotNull().cast("int")) * 100, 1).alias(c)
                for c in ["code", "product_name", "countries_tags", "categories_tags",
                          "nutriscore_grade", "last_modified_t", "nutriments"]]))

# COMMAND ----------

bronze_schema = {f.name: f.dataType for f in spark.table(BRONZE_TABLE).schema.fields}

def lang_text(col_name):
    """Рядок -> [{lang:'main', text}] як у Parquet-дампі."""
    return F.when(F.col(col_name).isNotNull(),
                  F.array(F.struct(F.lit("main").alias("lang"), F.col(col_name).alias("text"))))

def nutriments_array():
    items = [
        F.struct(
            F.lit(n).alias("name"),
            F.lit(None).cast("float").alias("value"),
            F.col("nutriments")[f"{n}_100g"].cast("float").alias("100g"),
            F.lit(None).cast("float").alias("serving"),
            F.col("nutriments")[f"{n}_unit"].alias("unit"),
            F.lit(None).cast("float").alias("prepared_value"),
            F.lit(None).cast("float").alias("prepared_100g"),
            F.lit(None).cast("float").alias("prepared_serving"),
            F.lit(None).cast("string").alias("prepared_unit"),
        )
        for n in ALL_NUTRIENTS
    ]
    return F.filter(F.array(*items), lambda x: x["100g"].isNotNull())

converted = {
    "code":                     F.col("code"),
    "product_name":             lang_text("product_name"),
    "brands":                   F.col("brands"),
    "quantity":                 F.col("quantity"),
    "ingredients_text":         lang_text("ingredients_text"),
    "countries_tags":           F.col("countries_tags"),
    "categories_tags":          F.col("categories_tags"),
    "compared_to_category":     F.col("compared_to_category"),
    "nutriscore_grade":         F.col("nutriscore_grade"),
    "nutriscore_score":         F.col("nutriscore_score"),
    "nova_group":               F.col("nova_group"),
    "nutrition_data_per":       F.col("nutrition_data_per"),
    "obsolete":                 F.lower(F.coalesce("obsolete", F.lit(""))).isin("on", "true", "1"),
    "completeness":             F.col("completeness"),
    "data_quality_errors_tags": F.col("data_quality_errors_tags"),
    "last_modified_t":          F.col("last_modified_t"),
    "nutriments":               nutriments_array(),
}

src = (d.filter(F.col("code").isNotNull())
        .select(*[expr.cast(bronze_schema[c]).alias(c) for c, expr in converted.items()],
                F.col("_metadata.file_name").alias("_source_file"))   # input_file_name() не працює в UC
        .withColumn("_source", F.lit("daily_delta"))
        .withColumn("_ingested_at", F.current_timestamp()))

src = dedup_latest(src).withColumn(
    "_in_scope",
    F.coalesce(array_overlap_with("countries_tags", EU_COUNTRIES)
               & array_overlap_with("categories_tags", ALL_CATEGORY_TAGS), F.lit(False)))
src = src.cache()

print(f"Унікальних продуктів у дельтах: {src.count():,}, з них у межах проєкту: {src.filter('_in_scope').count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. MERGE у bronze

# COMMAND ----------

delta_cols = list(converted) + ["_source", "_source_file", "_ingested_at"]
assignments = {c: f"s.`{c}`" for c in delta_cols}

(DeltaTable.forName(spark, BRONZE_TABLE).alias("t")
    .merge(src.alias("s"), "t.code = s.code")
    .whenMatchedDelete(condition="NOT s._in_scope AND s.last_modified_t > t.last_modified_t")
    .whenMatchedUpdate(condition="s._in_scope AND s.last_modified_t > t.last_modified_t", set=assignments)
    .whenNotMatchedInsert(condition="s._in_scope", values=assignments)
    .execute())

metrics = (spark.sql(f"DESCRIBE HISTORY {BRONZE_TABLE} LIMIT 1")
                .select("operationMetrics").first()[0])
inserted = int(metrics.get("numTargetRowsInserted", 0))
updated  = int(metrics.get("numTargetRowsUpdated", 0))
deleted  = int(metrics.get("numTargetRowsDeleted", 0))
print(f"MERGE: додано {inserted:,}, оновлено {updated:,}, видалено (вийшли за межі проєкту) {deleted:,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Журнал і перевірка

# COMMAND ----------

per_file = {r["_source_file"]: r["count"] for r in
            src.filter("_in_scope").groupBy("_source_file").count().collect()}
log([("daily_delta", f, f"{DELTA_BASE_URL}/{f}", f"{RAW_DELTA_DIR}/{f}",
      os.path.getsize(f"{RAW_DELTA_DIR}/{f}"), per_file.get(f, 0), "loaded", datetime.utcnow())
     for f in new_files])

b = spark.table(BRONZE_TABLE)
n_b, n_codes = b.count(), b.select("code").distinct().count()
assert n_b == n_codes, f"Після MERGE з'явились дублікати code: {n_b - n_codes:,}"
print(f"Bronze: {n_b:,} рядків, один рядок на code — ок")

display(spark.table(INGEST_LOG_TABLE).orderBy(F.desc("logged_at")).limit(20))