# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 05 · Gold
# MAGIC
# MAGIC `silver.products` → три gold-таблиці, з якими працюють аналіз, рекомендатор і дашборд.
# MAGIC
# MAGIC | Таблиця | Рядок | Для чого |
# MAGIC |---|---|---|
# MAGIC | `gold.product_features` | продукт × країна | фічі продукту: місце в категорії, чи є здоровіша альтернатива, текст для ембедінгу; рекомендатор і вкладка «Продукти» |
# MAGIC | `gold.category_country_stats` | група × країна | розподіли нутрієнтів і Nutri-Score, частка продуктів з альтернативою; питання 2, вкладка «Країни» |
# MAGIC | `gold.category_stats` | група (унікальні продукти) | ті самі показники без розбивки по країнах; питання 1, вкладка «Категорії» |
# MAGIC
# MAGIC **Що вважаємо здоровішою альтернативою.** Продукт у тій самій країні і тій самій вузькій категорії
# MAGIC (`fine_category`) з кращим Nutri-Score. Вузька категорія потрібна, щоб замінник справді міг замінити продукт:
# MAGIC йогурт міняємо на йогурт, а не на воду.
# MAGIC
# MAGIC Таблиці перераховуються повністю при кожному запуску.

# COMMAND ----------

# MAGIC %run ./config

# COMMAND ----------

GOLD = f"{CATALOG}.gold"
FEATURES_TABLE   = f"{GOLD}.product_features"
CELL_STATS_TABLE = f"{GOLD}.category_country_stats"
CAT_STATS_TABLE  = f"{GOLD}.category_stats"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {GOLD}")

KEY = list(KEY_NUTRIENTS.values())         
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]
Q_NAMES = ["p10", "p25", "p50", "p75", "p90"]

s = spark.table(SILVER_TABLE)
n_silver = s.count()
print(f"Silver: {n_silver:,} рядків (продукт × країна)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. `product_features`
# MAGIC
# MAGIC - `fine_key` — вузька категорія; якщо її немає, береться група аналізу.
# MAGIC - `*_pct_in_cell` — місце продукту серед групи в його країні: 0 = найменше цукру/солі/жирів, 1 = найбільше.
# MAGIC - `n_better_in_fine` — скільки продуктів у тій самій країні й вузькій категорії мають кращий Nutri-Score.
# MAGIC - `has_ab_alt_in_fine` — чи є в тій самій країні й вузькій категорії продукт з Nutri-Score A або B.
# MAGIC - `embedding_text` — назва, категорія й інгредієнти одним рядком для рекомендатора.

# COMMAND ----------

fine_clean = F.regexp_replace(F.col("fine_category"), "^en:", "")
fine_key = F.when(F.col("fine_category").isNull() | (F.col("fine_category") == "en:null"),
                  F.col("analysis_category")).otherwise(fine_clean)

base = s.withColumn("fine_key", fine_key)

w_cell = Window.partitionBy("country", "analysis_category")
w_fine = Window.partitionBy("country", "fine_key")
w_fine_better = w_fine.orderBy("nutriscore_rank").rangeBetween(Window.unboundedPreceding, -1)
w_cell_better = w_cell.orderBy("nutriscore_rank").rangeBetween(Window.unboundedPreceding, -1)

features = (base
    .withColumn("n_in_cell", F.count("*").over(w_cell))
    .withColumn("n_in_fine", F.count("*").over(w_fine))
    .withColumn("n_better_in_cell", F.count("*").over(w_cell_better))
    .withColumn("n_better_in_fine", F.count("*").over(w_fine_better))
    .withColumn("best_rank_in_fine", F.min("nutriscore_rank").over(w_fine))
    .withColumn("has_better_in_cell", F.col("n_better_in_cell") > 0)
    .withColumn("has_better_in_fine", F.col("n_better_in_fine") > 0)
    .withColumn("has_ab_alt_in_fine", F.col("best_rank_in_fine") <= 2)
    .withColumn("sugars_pct_in_cell", F.round(F.percent_rank().over(w_cell.orderBy("sugars_100g")), 3))
    .withColumn("salt_pct_in_cell",   F.round(F.percent_rank().over(w_cell.orderBy("salt_100g")), 3))
    .withColumn("sat_fat_pct_in_cell", F.round(F.percent_rank().over(w_cell.orderBy("sat_fat_100g")), 3))
    .withColumn("embedding_text", F.concat_ws(" | ",
        F.col("product_name"),
        F.regexp_replace(F.col("fine_key"), "-", " "),
        F.coalesce(F.substring("ingredients_text", 1, 500), F.lit(""))))
    .select(
        "code", "country", "product_name", "brands", "quantity",
        "analysis_category", "fine_key",
        "nutriscore_grade", "nutriscore_rank", "nutriscore_score", "nova_group",
        *ALL_NUTRIENTS.values(),
        "ingredients_text", "has_ingredients",
        "n_in_cell", "n_in_fine", "n_better_in_cell", "n_better_in_fine",
        "best_rank_in_fine", "has_better_in_cell", "has_better_in_fine", "has_ab_alt_in_fine",
        "sugars_pct_in_cell", "salt_pct_in_cell", "sat_fat_pct_in_cell",
        "embedding_text",
        F.current_timestamp().alias("_processed_at"),
    ))

(features.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(FEATURES_TABLE))
spark.sql(f"""COMMENT ON TABLE {FEATURES_TABLE} IS
  'Фічі продуктів. Рядок = продукт × країна. Альтернатива = та сама країна і вузька категорія (fine_key), кращий Nutri-Score.'""")

pf = spark.table(FEATURES_TABLE).cache()
print(f"product_features: {pf.count():,} рядків")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Агрегати
# MAGIC Однакові показники для обох таблиць: квантилі ключових нутрієнтів, частки кожного класу Nutri-Score,
# MAGIC частка продуктів зі здоровішою альтернативою.

# COMMAND ----------

def stats_aggs():
    aggs = [F.count("*").alias("n_products")]
    for c in KEY:
        aggs.append(F.percentile_approx(c, QUANTILES, 1000).alias(f"_{c}_q"))
    for g, r in zip("abcde", range(1, 6)):
        aggs.append(F.round(F.avg((F.col("nutriscore_rank") == r).cast("int")), 4).alias(f"share_{g}"))
    aggs += [
        F.round(F.avg((F.col("nutriscore_rank") <= 2).cast("int")), 4).alias("share_ab"),
        F.round(F.avg((F.col("nutriscore_rank") >= 4).cast("int")), 4).alias("share_de"),
        F.round(F.avg("nutriscore_rank"), 3).alias("mean_nutriscore_rank"),
        F.round(F.avg(F.col("has_better_in_fine").cast("int")), 4).alias("share_has_better_alt"),
        F.round(F.avg(F.when(F.col("nutriscore_rank") >= 4,
                             F.col("has_ab_alt_in_fine").cast("int"))), 4).alias("share_de_with_ab_alt"),
    ]
    return aggs

def unpack_quantiles(df):
    for c in KEY:
        short = c.replace("_100g", "")
        for i, q in enumerate(Q_NAMES):
            df = df.withColumn(f"{short}_{q}", F.round(F.col(f"_{c}_q")[i], 3))
        df = df.withColumn(f"{short}_iqr", F.round(F.col(f"{short}_p75") - F.col(f"{short}_p25"), 3))
        df = df.drop(f"_{c}_q")
    return df

# COMMAND ----------

cell_stats = unpack_quantiles(
    pf.groupBy("country", "analysis_category").agg(*stats_aggs())
).orderBy("analysis_category", "country")

(cell_stats.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(CELL_STATS_TABLE))
spark.sql(f"COMMENT ON TABLE {CELL_STATS_TABLE} IS 'Розподіли нутрієнтів і Nutri-Score: група × країна.'")

per_product = (pf.groupBy("code").agg(
        F.first("analysis_category").alias("analysis_category"),
        F.first("nutriscore_rank").alias("nutriscore_rank"),
        *[F.first(c).alias(c) for c in KEY],
        F.max(F.col("has_better_in_fine").cast("int")).cast("boolean").alias("has_better_in_fine"),
        F.max(F.col("has_ab_alt_in_fine").cast("int")).cast("boolean").alias("has_ab_alt_in_fine"),
    ))

cat_stats = unpack_quantiles(
    per_product.groupBy("analysis_category").agg(*stats_aggs())
).orderBy("analysis_category")

(cat_stats.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(CAT_STATS_TABLE))
spark.sql(f"COMMENT ON TABLE {CAT_STATS_TABLE} IS 'Розподіли нутрієнтів і Nutri-Score по групах, кожен продукт один раз.'")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Перевірки

# COMMAND ----------

n_pf = pf.count()
cs = spark.table(CELL_STATS_TABLE)
ct = spark.table(CAT_STATS_TABLE)

checks = {
    "product_features має стільки ж рядків, як silver": n_pf == n_silver,
    "ключ (code, country) унікальний": n_pf == pf.select("code", "country").distinct().count(),
    f"category_country_stats: {len(ANALYSIS_GROUPS)} груп × {len(EU_COUNTRIES)} країн":
        cs.count() == len(ANALYSIS_GROUPS) * len(EU_COUNTRIES),
    f"category_stats: {len(ANALYSIS_GROUPS)} груп": ct.count() == len(ANALYSIS_GROUPS),
    "сума продуктів у category_country_stats = рядки product_features":
        cs.agg(F.sum("n_products")).first()[0] == n_pf,
    "частки Nutri-Score дають 1":
        cs.filter(F.abs(F.col("share_a") + F.col("share_b") + F.col("share_c")
                        + F.col("share_d") + F.col("share_e") - 1) > 0.001).count() == 0,
}
for name, ok in checks.items():
    print(f"{'✓' if ok else '✗'} {name}")
assert all(checks.values()), "Перевірки gold не пройдено"

# COMMAND ----------

display(ct.select("analysis_category", "n_products", "sugars_p50", "sugars_iqr",
                  "salt_p50", "sat_fat_p50", "share_ab", "share_de", "share_de_with_ab_alt")
          .orderBy(F.desc("share_de_with_ab_alt")))

# COMMAND ----------

display(pf.filter("analysis_category = 'breakfast_cereals' AND country = 'France'")
          .select("product_name", "brands", "fine_key", "nutriscore_grade", "sugars_100g",
                  "sugars_pct_in_cell", "n_in_fine", "n_better_in_fine", "has_ab_alt_in_fine")
          .limit(20))

pf.unpersist()

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок.** Я побудувала три gold-таблиці, і всі перевірки пройшли: `product_features` має 547 873 рядки, стільки ж, скільки silver, з унікальним ключем продукт × країна, `category_country_stats` містить усі 216 клітинок 27 груп і 8 країн, а `category_stats` усі 27 груп. На цих таблицях працюють аналіз, рекомендатор, якому я підготувала текст для ембедінгу і ознаки наявності кращого продукту в тій самій вузькій категорії, і дашборд.