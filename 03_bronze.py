# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 03 · Bronze
# MAGIC
# MAGIC Сирий Parquet-дамп з volume → Delta-таблиця `bronze.products`, обрізана до 8 країн і категорій проєкту
# MAGIC (`config.filter_scope`). Схема лишається **сирою**, як у дампі: розпакування, очистка й групування — у silver.
# MAGIC
# MAGIC - Один рядок на `code` (найновіший `last_modified_t`), щоб денні дельти можна було вливати через `MERGE` по `code`.
# MAGIC - Службові колонки: `_source`, `_source_file`, `_ingested_at`.
# MAGIC - Запускається **один раз** після `01_raw_download` (і повторно, якщо треба перезалити повний дамп).
# MAGIC   Щоденні оновлення — ноутбук `04_bronze_daily_delta`.

# COMMAND ----------

# MAGIC %run ./config

# COMMAND ----------

from datetime import datetime

raw = spark.read.parquet(RAW_FULL)
n_raw = raw.count()
print(f"Сирий дамп: {n_raw:,} продуктів")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Обрізання до обсягу проєкту і дедуплікація

# COMMAND ----------

bronze = (dedup_latest(filter_scope(raw))
          .withColumn("_source", F.lit("full_dump"))
          .withColumn("_source_file", F.lit(RAW_FULL))
          .withColumn("_ingested_at", F.current_timestamp()))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Запис у Delta

# COMMAND ----------

(bronze.write
       .mode("overwrite")
       .option("overwriteSchema", "true")
       .saveAsTable(BRONZE_TABLE))

spark.sql(f"""
  COMMENT ON TABLE {BRONZE_TABLE} IS
  'Open Food Facts, сира схема. Обрізано до 8 країн і категорій проєкту (config.filter_scope), один рядок на code. Джерело: повний Parquet-дамп + денні дельти.'
""")

try:
    spark.sql(f"ALTER TABLE {BRONZE_TABLE} CLUSTER BY (code)")
    spark.sql(f"OPTIMIZE {BRONZE_TABLE}")
    print("Liquid clustering по code увімкнено")
except Exception as e:
    print(f"Кластеризацію пропущено: {str(e)[:200]}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Перевірки

# COMMAND ----------

b = spark.table(BRONZE_TABLE)
n_bronze = b.count()
n_codes = b.select("code").distinct().count()
print(f"Рядків у bronze: {n_bronze:,}  ({n_bronze / n_raw:.1%} сирого дампу)")
assert n_bronze == n_codes, f"Дублікати code: {n_bronze - n_codes:,}"
assert n_bronze > 0, "Bronze порожній"
print("Один рядок на code — ок")

display(b.select(F.explode("countries_tags").alias("country"))
         .filter(F.col("country").isin(EU_COUNTRIES))
         .groupBy("country").count().orderBy(F.desc("count")))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Журнал

# COMMAND ----------

spark.createDataFrame(
    [("full_dump", RAW_FULL.split("/")[-1], None, RAW_FULL, None, n_bronze, "loaded", datetime.utcnow())],
    spark.table(INGEST_LOG_TABLE).schema,
).write.mode("append").saveAsTable(INGEST_LOG_TABLE)

display(spark.table(INGEST_LOG_TABLE).orderBy(F.desc("logged_at")).limit(5))