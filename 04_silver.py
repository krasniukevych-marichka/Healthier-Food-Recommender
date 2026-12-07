# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 05 · Silver
# MAGIC
# MAGIC `bronze.products` → `silver.products`: очищені й нормалізовані дані, з якими працюють gold, аналіз,
# MAGIC рекомендатор і дашборд. Правила обґрунтовано в `02_eda`, самі правила — у `config`.
# MAGIC
# MAGIC **Кроки:**
# MAGIC 1. Розпакування сирої схеми в плоскі колонки (`flatten_products`).
# MAGIC 2. Група аналізу (`analysis_category`) і вузька категорія (`fine_category`); продукти поза групами й мед — відкидаються.
# MAGIC 3. Дедуплікація за `code`.
# MAGIC 4. Правила якості (`QUALITY_RULES`).
# MAGIC 5. Розгортання по країнах: **один рядок = продукт × країна** (лише 8 обраних країн).
# MAGIC
# MAGIC **Ключ таблиці:** (`code`, `country`). Таблиця перераховується повністю при кожному запуску
# MAGIC (~0,5 млн рядків — це швидко і простіше за інкрементальне оновлення).
# MAGIC
# MAGIC Наприкінці — стратифікований семпл `silver.products_sample` для інших етапів.

# COMMAND ----------

# MAGIC %run ./config

# COMMAND ----------

COUNTRY_NAMES = {
    "en:france": "France", "en:germany": "Germany", "en:spain": "Spain", "en:italy": "Italy",
    "en:united-kingdom": "United Kingdom", "en:belgium": "Belgium",
    "en:switzerland": "Switzerland", "en:netherlands": "Netherlands",
}
NUTRISCORE_RANK = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5}

SAMPLE_PER_CELL = 200   # продуктів на клітинку «країна × група» у семплі

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1–4. Розпакування, групи, дедуплікація, очистка

# COMMAND ----------

bronze = spark.table(BRONZE_TABLE)
n_bronze = bronze.count()

flat = (flatten_products(bronze)
        .filter(F.col("analysis_category").isNotNull()))
products = apply_quality_rules(dedup_latest(flat)).cache()

n_products = products.count()
print(f"Bronze:                    {n_bronze:,}")
print(f"Після групування й очистки: {n_products:,} продуктів")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Продукт × країна і фінальні колонки

# COMMAND ----------

country_map = F.create_map(*[F.lit(x) for kv in COUNTRY_NAMES.items() for x in kv])
rank_map = F.create_map(*[F.lit(x) for kv in NUTRISCORE_RANK.items() for x in kv])

silver = (products
    .select("*", F.explode("countries_tags").alias("country_tag"))
    .filter(F.col("country_tag").isin(EU_COUNTRIES))
    .select(
        "code",
        F.col("country_tag"),
        country_map[F.col("country_tag")].alias("country"),
        F.trim("name").alias("product_name"),
        F.trim("brands").alias("brands"),
        "quantity",
        "analysis_category",
        "fine_category",
        "categories_tags",
        F.col("nutriscore_grade"),
        rank_map[F.col("nutriscore_grade")].alias("nutriscore_rank"),     # 1 = A (найкраще) … 5 = E
        "nutriscore_score",
        "nova_group",
        *[F.round(F.col(c), 3).alias(c) for c in ALL_NUTRIENTS.values()],
        F.trim("ingredients").alias("ingredients_text"),
        (F.col("ingredients").isNotNull() & (F.trim("ingredients") != "")).alias("has_ingredients"),
        F.to_timestamp(F.from_unixtime("last_modified_t")).alias("last_modified_at"),
        F.current_timestamp().alias("_processed_at"),
    ))

# COMMAND ----------

(silver.write
       .mode("overwrite")
       .option("overwriteSchema", "true")
       .saveAsTable(SILVER_TABLE))

spark.sql(f"""
  COMMENT ON TABLE {SILVER_TABLE} IS
  'Очищені продукти Open Food Facts. Рядок = продукт × країна (8 країн). analysis_category — 27 груп для аналізу; fine_category — вузька категорія OFF для рекомендатора. Правила очистки: config.QUALITY_RULES, обґрунтування: 02_eda.'
""")

col_comments = {
    "code": "Штрихкод продукту (EAN)",
    "country": "Країна продажу",
    "analysis_category": "Група для аналізу (27 груп, config.ANALYSIS_GROUPS)",
    "fine_category": "Найспецифічніша категорія від OFF (compared_to_category)",
    "nutriscore_rank": "1 = A (найкраще) … 5 = E",
    "has_ingredients": "Чи є текст інгредієнтів (є лише в ~57% продуктів)",
}
for c, txt in col_comments.items():
    spark.sql(f"ALTER TABLE {SILVER_TABLE} ALTER COLUMN {c} COMMENT '{txt}'")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Перевірки якості

# COMMAND ----------

s = spark.table(SILVER_TABLE)
n_silver = s.count()
print(f"Рядків у silver (продукт × країна): {n_silver:,}")

checks = {
    "ключ (code, country) унікальний":
        n_silver == s.select("code", "country").distinct().count(),
    "немає NULL у ключових колонках":
        s.filter(F.col("product_name").isNull() | F.col("country").isNull()
                 | F.col("analysis_category").isNull() | F.col("nutriscore_rank").isNull()
                 | F.col("sugars_100g").isNull() | F.col("salt_100g").isNull()
                 | F.col("fat_100g").isNull() | F.col("sat_fat_100g").isNull()).count() == 0,
    "нутрієнти в межах 0–100 г":
        s.filter((F.least(*[F.col(c) for c in KEY_NUTRIENTS.values()]) < 0)
                 | (F.greatest(*[F.col(c) for c in KEY_NUTRIENTS.values()]) > 100)).count() == 0,
    "лише 8 обраних країн":
        s.select("country").distinct().count() <= len(EU_COUNTRIES),
}
for name, ok in checks.items():
    print(f"{'✓' if ok else '✗'} {name}")
assert all(checks.values()), "Перевірки silver не пройдено"

# COMMAND ----------

display(s.groupBy("analysis_category").pivot("country", list(COUNTRY_NAMES.values())).count()
         .na.fill(0).orderBy("analysis_category"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Семпл для інших етапів
# MAGIC Стратифікований: до 200 випадкових продуктів на кожну клітинку «країна × група».
# MAGIC Так у семплі є всі групи й країни, навіть малі (простий `sample(5%)` дав би 7–10 продуктів у найменших клітинках).

# COMMAND ----------

w = Window.partitionBy("country", "analysis_category").orderBy(F.rand(seed=42))
sample = (s.withColumn("_rn", F.row_number().over(w))
           .filter(F.col("_rn") <= SAMPLE_PER_CELL)
           .drop("_rn"))

(sample.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(SILVER_SAMPLE_TABLE))
spark.sql(f"COMMENT ON TABLE {SILVER_SAMPLE_TABLE} IS "
          f"'Семпл silver.products: до {SAMPLE_PER_CELL} продуктів на клітинку країна × група (seed=42).'")

print(f"Семпл: {spark.table(SILVER_SAMPLE_TABLE).count():,} рядків → {SILVER_SAMPLE_TABLE}")

# COMMAND ----------

display(spark.table(SILVER_SAMPLE_TABLE).limit(20))