# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 00 · Setup
# MAGIC
# MAGIC Створює структуру проєкту в Unity Catalog:
# MAGIC - catalog (або використовує наявний)
# MAGIC - schemas `bronze`, `silver`, `gold`
# MAGIC - volume `bronze.raw` для сирих файлів (повний дамп і денні дельти)
# MAGIC - таблицю `bronze.ingest_log` для журналу завантажень
# MAGIC
# MAGIC Запускається **один раз**. Повторний запуск безпечний (`IF NOT EXISTS`).

# COMMAND ----------

dbutils.widgets.removeAll()

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace", "Catalog")
CATALOG = dbutils.widgets.get("catalog").strip()
print(f"Catalog: {CATALOG}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Catalog

# COMMAND ----------

existing = [r[0] for r in spark.sql("SHOW CATALOGS").collect()]

if CATALOG in existing:
    print(f"Catalog '{CATALOG}' вже існує")
else:
    try:
        spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
        print(f"Catalog '{CATALOG}' створено")
    except Exception as e:
        raise RuntimeError(
            f"Не вдалося створити catalog '{CATALOG}'.\n"
            f"Доступні catalogs: {existing}\n"
            f"Вкажіть один з них у віджеті 'catalog' і запустіть знову.\n\n{e}"
        )

spark.sql(f"USE CATALOG {CATALOG}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Schemas (медальйонна архітектура)

# COMMAND ----------

schemas = {
    "bronze": "Сирі дані Open Food Facts, обрізані до вибраних країн і категорій",
    "silver": "Очищені та нормалізовані дані",
    "gold":   "Агрегати, фічі продуктів і рекомендації",
}

for name, comment in schemas.items():
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{name} COMMENT '{comment}'")
    print(f"Schema {CATALOG}.{name} — ok")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Volume для сирих файлів
# MAGIC Структура:
# MAGIC ```
# MAGIC /Volumes/<catalog>/bronze/raw/
# MAGIC     full/    ← повний Parquet-дамп
# MAGIC     delta/   ← денні дельти (.json.gz)
# MAGIC ```

# COMMAND ----------

import os

spark.sql(f"""
  CREATE VOLUME IF NOT EXISTS {CATALOG}.bronze.raw
  COMMENT 'Сирі файли Open Food Facts: повний дамп і денні дельти'
""")

RAW_PATH = f"/Volumes/{CATALOG}/bronze/raw"
for sub in ["full", "delta"]:
    os.makedirs(f"{RAW_PATH}/{sub}", exist_ok=True)
    print(f"{RAW_PATH}/{sub} — ok")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Журнал завантажень
# MAGIC Кожен ноутбук завантаження (повний дамп, дельти) пише сюди рядок.
# MAGIC Так видно, що і коли потрапило в bronze, а ноутбук дельт знає, які файли вже оброблені.

# COMMAND ----------

spark.sql(f"""
  CREATE TABLE IF NOT EXISTS {CATALOG}.bronze.ingest_log (
    source_type   STRING    COMMENT 'full_dump | daily_delta',
    file_name     STRING,
    source_url    STRING,
    file_path     STRING,
    size_bytes    BIGINT,
    row_count     BIGINT,
    status        STRING    COMMENT 'downloaded | loaded | failed',
    logged_at     TIMESTAMP
  )
  COMMENT 'Журнал завантажень сирих файлів'
""")
print(f"Table {CATALOG}.bronze.ingest_log — ok")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Перевірка

# COMMAND ----------

display(spark.sql(f"SHOW SCHEMAS IN {CATALOG}"))
display(spark.sql(f"SHOW VOLUMES IN {CATALOG}.bronze"))
display(dbutils.fs.ls(RAW_PATH))