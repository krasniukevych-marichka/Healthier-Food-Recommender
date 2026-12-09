# Databricks notebook source
# MAGIC %md
# MAGIC # Експорт даних для локального запуску аппки
# MAGIC
# MAGIC Запасний варіант для демо: якщо Databricks App чи SQL warehouse недоступні, аппку можна
# MAGIC запустити на ноутбуці з цими parquet-файлами (`DATA_SOURCE=local`, див. `app/README.md`).
# MAGIC
# MAGIC Пише три таблиці у volume `gold.reports/app_data/`, кожну одним файлом.
# MAGIC Завантажте папку `app_data` через Catalog Explorer у `app/data/`.

# COMMAND ----------

CATALOG = "workspace"
OUT = f"/Volumes/{CATALOG}/gold/reports/app_data"
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.gold.reports")

tables = {
    "product_features": [
        "code", "country", "product_name", "brands", "quantity", "analysis_category", "fine_key",
        "nutriscore_grade", "nutriscore_rank", "nova_group",
        "sugars_100g", "salt_100g", "fat_100g", "sat_fat_100g", "energy_kcal_100g",
        "has_ingredients", "ingredients_text", "n_in_fine", "n_better_in_fine",
    ],
    "product_recommendations": None,
    "product_recommendation_candidates": ["country", "source_code", "recommended_code",
                                          "rank", "cosine_similarity"],
}

for name, cols in tables.items():
    df = spark.table(f"{CATALOG}.gold.{name}")
    if cols:
        df = df.select(*cols)
    if name == "product_features":  # повний склад аппці не потрібен, лише чи він є
        df = df.withColumn("ingredients_text", df.ingredients_text.substr(1, 40))
    df.coalesce(1).write.mode("overwrite").parquet(f"{OUT}/{name}")
    print(f"{name}: {df.count():,} рядків → {OUT}/{name}")
