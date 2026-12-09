# Databricks notebook source
# MAGIC %md
# MAGIC # 07 · Рекомендатор здоровіших альтернатив
# MAGIC
# MAGIC `gold.product_features` → ембедінги продуктів → `gold.product_recommendations`.
# MAGIC
# MAGIC **Дослідницьке питання 3.** Чи може модель знайти продукт, який підходить на заміну звичному та має кращий Nutri-Score або, за однакового Nutri-Score, нижчу групу NOVA?
# MAGIC
# MAGIC **Одиниця рекомендації** — продукт у конкретній країні. Один штрихкод отримує один ембедінг, а доступні заміни визначаються окремо для кожної країни.
# MAGIC
# MAGIC **Кроки роботи**
# MAGIC 1. Визначити, для яких продуктів достатньо даних і скільки кандидатів доступно.
# MAGIC 2. Побудувати ембедінги за назвою, категорією та складом.
# MAGIC 3. Знайти до трьох найбільш схожих кандидатів, які відповідають правилу покращення.
# MAGIC 4. Оцінити якість замін, записати результати в MLflow і підготувати Gold-таблицю для дашборду.

# COMMAND ----------

# MAGIC %run ./config

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Вхідні дані та повнота описів
# MAGIC
# MAGIC Читаємо зафіксовану версію `gold.product_features`. Для пошуку потрібні штрихкод, країна, назва, категорія `fine_key`, текст інгредієнтів і валідний Nutri-Score.
# MAGIC
# MAGIC Окремо рахуємо **унікальні штрихкоди** для побудови ембедінгів і **пари «продукт × країна»** для оцінки покриття. Продукт із невідомою NOVA може отримати заміну зі строго кращим Nutri-Score.

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window

FEATURES_TABLE = f"{CATALOG}.gold.product_features"

input_version = (
    spark.sql(f"DESCRIBE HISTORY {FEATURES_TABLE} LIMIT 1")
    .select("version")
    .first()["version"]
)

features = (
    spark.read.option("versionAsOf", input_version)
    .table(FEATURES_TABLE)
)

def has_text(column_name):
    return F.length(F.trim(F.col(column_name))) > 0

eligible = (
    has_text("code")
    & has_text("country")
    & has_text("fine_key")
    & has_text("product_name")
    & F.col("has_ingredients")
    & has_text("ingredients_text")
    & has_text("embedding_text")
    & F.col("nutriscore_rank").between(1, 5)
)

products = features.where(eligible)
valid_nova = F.col("nova_group").isin(1, 2, 3, 4)

print(f"Input: {FEATURES_TABLE}, Delta version: {input_version}")

profile = features.agg(
    F.count("*").alias("catalog_product_country"),
    F.countDistinct("code").alias("catalog_unique_products"),
    F.count(F.when(eligible, 1)).alias("ml_product_country"),
    F.countDistinct(F.when(eligible, F.col("code"))).alias("ml_unique_products"),
    F.count(F.when(eligible & valid_nova, 1)).alias("ml_rows_with_valid_nova"),
)

display(
    profile.withColumn(
        "ml_scope_pct",
        F.round(100 * F.col("ml_product_country") / F.col("catalog_product_country"), 2),
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Скільки продуктів мають потенційну заміну?
# MAGIC
# MAGIC Шукаємо кандидатів у тій самій країні та категорії `fine_key`. Кандидат проходить відбір за однієї з двох умов:
# MAGIC
# MAGIC - має кращий Nutri-Score, наприклад D → B;
# MAGIC - має такий самий Nutri-Score і нижчу NOVA, наприклад B/NOVA 4 → B/NOVA 3. Для такого порівняння обидва значення NOVA мають бути відомі.
# MAGIC
# MAGIC За кількістю продуктів у кожному класі обчислюємо число допустимих пар без побудови всіх комбінацій. Частка продуктів із хоча б одним кандидатом дає **верхню межу coverage** до перевірки текстової схожості.

# COMMAND ----------

group_key = ["country", "fine_key"]

# Один рядок на комбінацію країни, категорії, Nutri-Score та NOVA.
buckets = (
    products
    .withColumn("nova_valid", F.when(valid_nova, F.col("nova_group").cast("int")))
    .groupBy(*group_key, "nutriscore_rank", "nova_valid")
    .agg(F.count("*").alias("n_products"))
)

# Усі продукти зі строго кращим Nutri-Score у тій самій групі.
better_grade_window = (
    Window.partitionBy(*group_key)
    .orderBy("nutriscore_rank")
    .rangeBetween(Window.unboundedPreceding, -1)
)

# Продукти з тим самим Nutri-Score та строго меншою NOVA.
# Невідому NOVA пропускаємо при додаванні кандидатів.
lower_nova_window = (
    Window.partitionBy(*group_key, "nutriscore_rank")
    .orderBy("nova_valid")
    .rangeBetween(Window.unboundedPreceding, -1)
)

bucket_counts = (
    buckets
    .withColumn(
        "better_grade_candidates",
        F.coalesce(F.sum("n_products").over(better_grade_window), F.lit(0)),
    )
    .withColumn(
        "lower_nova_candidates",
        F.when(
            F.col("nova_valid").isNotNull(),
            F.coalesce(
                F.sum(
                    F.when(F.col("nova_valid").isNotNull(), F.col("n_products"))
                ).over(lower_nova_window),
                F.lit(0),
            ),
        ).otherwise(0),
    )
    .withColumn(
        "candidates_per_product",
        F.col("better_grade_candidates") + F.col("lower_nova_candidates"),
    )
)

group_profile = (
    bucket_counts
    .groupBy(*group_key)
    .agg(
        F.sum("n_products").alias("group_size"),
        F.sum(F.col("n_products") * F.col("candidates_per_product"))
         .alias("eligible_pairs"),
        F.sum(
            F.when(F.col("candidates_per_product") > 0, F.col("n_products"))
             .otherwise(0)
        ).alias("sources_with_candidate"),
    )
)

search_summary = group_profile.agg(
    F.count("*").alias("country_category_groups"),
    F.max("group_size").alias("largest_group"),
    F.sum("eligible_pairs").alias("total_eligible_pairs"),
    F.sum("sources_with_candidate").alias("sources_with_candidate"),
    F.sum("group_size").alias("ml_product_country"),
)

display(
    search_summary.withColumn(
        "max_coverage_within_ml_pct",
        F.round(100 * F.col("sources_with_candidate") / F.col("ml_product_country"), 2),
    )
)

display(
    group_profile
    .orderBy(F.desc("group_size"), "country", "fine_key")
    .limit(10)
)

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок за секціями 1–2 (Delta-версія 1).** Із 555 386 пар «продукт × країна» для моделі придатні 310 347 (55,88%). Вони охоплюють 270 667 унікальних штрихкодів, для яких потрібно побудувати ембедінги.
# MAGIC
# MAGIC У 261 146 придатних пар є хоча б одна потенційна заміна. Отже, до перевірки схожості максимальне покриття становить **84,15% серед придатних пар** або **47,02% від усього каталогу «продукт × країна»**. Фактичне покриття визначимо після відбору за схожістю.
# MAGIC
# MAGIC Загалом є 45 664 820 допустимих пар для порівняння. Із них 17 945 794 (39,3%) припадають на `France × groceries`. Перед вибором остаточного правила пошуку перевіримо, які типи продуктів потрапили до цієї групи.
# MAGIC
# MAGIC ## 2.1. Що входить до найбільшої групи `groceries`?
# MAGIC
# MAGIC Перевіряємо, які аналітичні категорії та продукти мають значення `fine_key = 'groceries'` у Франції. Це допоможе вирішити, чи достатньо ключа `(country, fine_key)` для пошуку взаємозамінних продуктів.

# COMMAND ----------

fr_groceries = products.where(
    (F.col("country") == "France") & (F.col("fine_key") == "groceries")
)

category_window = (
    Window.partitionBy("analysis_category")
    .orderBy(F.xxhash64("code"), "code")
)

# Для кожної категорії показуємо її розмір і три відтворювані приклади.
groceries_profile = (
    fr_groceries
    .withColumn("example_rank", F.row_number().over(category_window))
    .groupBy("analysis_category")
    .agg(
        F.count("*").alias("n_products"),
        F.sort_array(
            F.collect_list(
                F.when(F.col("example_rank") <= 3, F.col("product_name"))
            )
        ).alias("example_products"),
    )
    .orderBy(F.desc("n_products"), "analysis_category")
)

display(groceries_profile)

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок 2.1.** У Франції `fine_key = 'groceries'` охоплює 20 аналітичних категорій. Із 6 561 продукту 6 284 належать до соусів (95,78%). До тієї самої групи також потрапили сухарики, готові страви, пластівці та шоколад.
# MAGIC
# MAGIC Для `groceries` шукаємо кандидатів у межах однієї країни та однієї `analysis_category`. Для решти значень `fine_key` використовуємо початкове групування за країною й вузькою категорією. Подібність конкретних продуктів усередині кожної групи оцінюватимемо за ембедінгами.
# MAGIC
# MAGIC ## 2.2. Як уточнення категорії впливає на покриття?
# MAGIC
# MAGIC Порівнюємо початкове й уточнене правила на тій самій версії Gold. Вимірюємо, скільки потенційних пар відсіюється та скільки пар «продукт × країна» втрачають останнього доступного кандидата.
# MAGIC
# MAGIC Верхню межу coverage в обох випадках рахуємо від усіх придатних пар «продукт × країна».

# COMMAND ----------

search_products = products.withColumn(
    "search_category",
    F.when(F.col("fine_key") == "groceries", F.col("analysis_category"))
     .otherwise(F.col("fine_key")),
)

search_key = ["country", "fine_key", "search_category"]

# У групі groceries рахуємо продукти кожного класу Nutri-Score і NOVA.
grocery_buckets = (
    search_products
    .where(F.col("fine_key") == "groceries")
    .withColumn("nova_valid", F.when(valid_nova, F.col("nova_group").cast("int")))
    .groupBy(*search_key, "nutriscore_rank", "nova_valid")
    .count()
    .withColumnRenamed("count", "n_products")
)

# Порівнюємо лише агреговані класи в межах однієї групи.
# Один рядок тут може представляти багато продуктів.
source = grocery_buckets.alias("s")
candidate = grocery_buckets.alias("c")

better_grade = F.col("c.nutriscore_rank") < F.col("s.nutriscore_rank")
same_grade_lower_nova = (
    (F.col("c.nutriscore_rank") == F.col("s.nutriscore_rank"))
    & (F.col("c.nova_valid") < F.col("s.nova_valid"))
)

grocery_counts = (
    source.join(candidate, on=search_key, how="inner")
    .groupBy(
        *search_key,
        F.col("s.nutriscore_rank"),
        F.col("s.nova_valid"),
        F.col("s.n_products"),
    )
    .agg(
        F.sum(
            F.when(better_grade | same_grade_lower_nova, F.col("c.n_products"))
             .otherwise(0)
        ).alias("candidates_per_product")
    )
)

refined_groceries = (
    grocery_counts.groupBy(*search_key)
    .agg(
        F.sum("n_products").alias("group_size"),
        F.sum(F.col("n_products") * F.col("candidates_per_product"))
         .alias("eligible_pairs"),
        F.sum(F.when(F.col("candidates_per_product") > 0, F.col("n_products")).otherwise(0))
         .alias("sources_with_candidate"),
    )
)

other_groups = (
    group_profile
    .where(F.col("fine_key") != "groceries")
    .withColumn("search_category", F.col("fine_key"))
)

refined_group_profile = other_groups.unionByName(refined_groceries)

def summarize_search(groups, rule):
    return (
        groups.agg(
            F.sum("group_size").alias("ml_product_country"),
            F.sum("eligible_pairs").alias("eligible_pairs"),
            F.sum("sources_with_candidate").alias("sources_with_candidate"),
        )
        .withColumn("rule", F.lit(rule))
        .withColumn(
            "max_coverage_within_ml_pct",
            F.round(100 * F.col("sources_with_candidate") / F.col("ml_product_country"), 2),
        )
        .select(
            "rule", "ml_product_country", "eligible_pairs",
            "sources_with_candidate", "max_coverage_within_ml_pct",
        )
    )

comparison = summarize_search(group_profile, "1. Початкове правило").unionByName(
    summarize_search(refined_group_profile, "2. Уточнене правило")
)

display(comparison.orderBy("rule"))

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок 2.2.** Після поділу `groceries` за аналітичною категорією кількість допустимих пар зменшилася з 45 664 820 до 43 912 148 (−3,84%). При цьому 261 025 із 310 347 пар «продукт × країна» зберегли хоча б одного кандидата. Верхня межа покриття знизилася лише на 0,04 відсоткового пункту, до 84,11%.
# MAGIC
# MAGIC Використовуємо уточнений ключ пошуку. Фактичне покриття виміряємо після перевірки текстової схожості.
# MAGIC
# MAGIC ## 3. Багатомовні ембедінги продуктів
# MAGIC
# MAGIC Модель `paraphrase-multilingual-MiniLM-L12-v2` кодує `embedding_text`, який містить назву продукту, категорію та інгредієнти. Для кожного штрихкоду будуємо 384-вимірний вектор і нормалізуємо його до одиничної довжини. Тоді косинусну схожість двох продуктів можна обчислити як скалярний добуток їхніх векторів.
# MAGIC
# MAGIC ### 3.1. Тестовий батч на французьких соусах
# MAGIC
# MAGIC Вибираємо 32 продукти з групи `France × groceries × sauces`. Перевіряємо завантаження моделі, розмірність і норму векторів. Переглядаємо найближчі за текстом пари, щоб побачити, які саме соуси модель вважає схожими. Правило Nutri-Score/NOVA для цієї діагностичної вибірки застосуємо окремо на етапі рекомендацій.

# COMMAND ----------

# MAGIC %pip install sentence-transformers
# MAGIC
# MAGIC import time
# MAGIC
# MAGIC import numpy as np
# MAGIC from sentence_transformers import SentenceTransformer
# MAGIC
# MAGIC MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# MAGIC PILOT_SIZE = 32
# MAGIC
# MAGIC # Стабільна вибірка з тієї самої версії Gold при повторному запуску.
# MAGIC pilot = (
# MAGIC     search_products
# MAGIC     .where(
# MAGIC         (F.col("country") == "France")
# MAGIC         & (F.col("fine_key") == "groceries")
# MAGIC         & (F.col("search_category") == "sauces")
# MAGIC     )
# MAGIC     .select("code", "product_name", "embedding_text")
# MAGIC     .orderBy(F.xxhash64("code"), "code")
# MAGIC     .limit(PILOT_SIZE)
# MAGIC     .toPandas()
# MAGIC )
# MAGIC
# MAGIC assert len(pilot) == PILOT_SIZE, f"У вибірці {len(pilot)} продуктів"
# MAGIC assert pilot["code"].is_unique, "У вибірці повторюються штрихкоди"
# MAGIC
# MAGIC # Для малого тестового батчу достатньо CPU.
# MAGIC model = SentenceTransformer(MODEL_ID, device="cpu")
# MAGIC
# MAGIC start = time.perf_counter()
# MAGIC vectors = model.encode(
# MAGIC     pilot["embedding_text"].tolist(),
# MAGIC     batch_size=16,
# MAGIC     normalize_embeddings=True,
# MAGIC     convert_to_numpy=True,
# MAGIC     show_progress_bar=False,
# MAGIC )
# MAGIC encode_seconds = time.perf_counter() - start
# MAGIC
# MAGIC norms = np.linalg.norm(vectors, axis=1)
# MAGIC
# MAGIC assert vectors.shape == (PILOT_SIZE, 384), f"Неочікувана форма: {vectors.shape}"
# MAGIC assert np.isfinite(vectors).all(), "У векторах є NaN або нескінченні значення"
# MAGIC assert np.allclose(norms, 1.0, atol=1e-5), "Є ненормалізовані вектори"
# MAGIC
# MAGIC print(f"Продуктів: {len(pilot)} | Розмірність: {vectors.shape[1]}")
# MAGIC print(f"Норми векторів: {norms.min():.6f} – {norms.max():.6f}")
# MAGIC print(f"Час кодування без завантаження моделі: {encode_seconds:.2f} с")

# COMMAND ----------

import pandas as pd

similarities = vectors @ vectors.T

# Верхній трикутник виключає порівняння із собою та повтори A–B / B–A.
left, right = np.triu_indices(len(pilot), k=1)

pilot_pairs = pd.DataFrame({
    "product_1": pilot["product_name"].to_numpy()[left],
    "product_2": pilot["product_name"].to_numpy()[right],
    "cosine_similarity": similarities[left, right],
})

display(
    pilot_pairs.nlargest(5, "cosine_similarity")
    .round({"cosine_similarity": 4})
)

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок 3.1.** Модель закодувала 32 продукти за 2,70 с без урахування завантаження моделі. Усі вектори мають 384 компоненти й одиничну норму. Найближчою парою стали `Pesto al basilico` та `Pesto al limone` (cosine 0,845). Для прованського соусу серед найближчих опинилися Napoletana та arrabbiata.
# MAGIC
# MAGIC Приклади показують, що модель розрізняє типи соусів усередині широкої категорії. Для вибору порога схожості окремо перевіримо пари з різних категорій і діапазонів cosine.
# MAGIC
# MAGIC ### 3.2. Один ембедінг на штрихкод і тест на Spark-воркерах
# MAGIC
# MAGIC Один продукт може продаватися в кількох країнах. Перевіряємо, що кожному штрихкоду відповідає один текст для ембедінгу, і формуємо вхід моделі з одним рядком на `code`.
# MAGIC
# MAGIC На відтворюваній вибірці зі 128 штрихкодів перевіряємо пакетне кодування через `mapInPandas`. Кожен Spark-воркер отримує свою частину текстів і повертає штрихкод, хеш тексту та вектор. Хеш знадобиться для повторного використання готових ембедінгів після оновлення каталогу.

# COMMAND ----------

embedding_inputs = (
    search_products
    .select("code", "embedding_text")
    .distinct()
    .withColumn("text_hash", F.sha2("embedding_text", 256))
)

input_stats = embedding_inputs.agg(
    F.count("*").alias("unique_code_text_pairs"),
    F.countDistinct("code").alias("unique_codes"),
).first()

print(f"Унікальних пар (штрихкод, текст): {input_stats.unique_code_text_pairs:,}")
print(f"Унікальних штрихкодів:            {input_stats.unique_codes:,}")

assert input_stats.unique_code_text_pairs == input_stats.unique_codes, (
    "Для одного або кількох штрихкодів є різні embedding_text. "
    "Перед кодуванням потрібно перевірити ці продукти."
)

# COMMAND ----------

from huggingface_hub import model_info

EMBEDDINGS_TABLE = f"{CATALOG}.gold.product_embeddings"
MODEL_REVISION = model_info(MODEL_ID).sha

assert MODEL_REVISION, "Не вдалося визначити ревізію моделі"

spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {EMBEDDINGS_TABLE} (
        code STRING,
        text_hash STRING,
        model_id STRING,
        model_revision STRING,
        embedding ARRAY<FLOAT>
    )
    USING DELTA
""")

print(f"Таблиця: {EMBEDDINGS_TABLE}")
print(f"Модель:  {MODEL_ID}")
print(f"Ревізія: {MODEL_REVISION}")

# COMMAND ----------

from typing import Iterator

import pandas as pd

EMBEDDING_DIM = 384
ENCODE_BATCH_SIZE = 16
WORKER_TEST_SIZE = 128

def encode_products(batches: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
    import os
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    from sentence_transformers import SentenceTransformer

    # Завантажуємо модель один раз на партицію, потім кодуємо її батчі.
    encoder = SentenceTransformer(MODEL_ID, revision=MODEL_REVISION, device="cpu")

    for batch in batches:
        vectors = encoder.encode(
            batch["embedding_text"].tolist(),
            batch_size=ENCODE_BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        yield pd.DataFrame({
            "code": batch["code"].tolist(),
            "text_hash": batch["text_hash"].tolist(),
            "embedding": vectors.tolist(),
        })

embedding_schema = "code STRING, text_hash STRING, embedding ARRAY<FLOAT>"

worker_test_inputs = (
    embedding_inputs
    .orderBy(F.xxhash64("code"), "code")
    .limit(WORKER_TEST_SIZE)
    .repartition(2)
)

worker_test_vectors = worker_test_inputs.mapInPandas(
    encode_products,
    schema=embedding_schema,
)

# Ця агрегація запускає кодування й повертає на драйвер лише один рядок.
vector_norm = F.sqrt(
    F.aggregate(
        "embedding",
        F.lit(0.0),
        lambda total, x: total + x.cast("double") * x.cast("double"),
    )
)

valid_vector = (
    (F.size("embedding") == EMBEDDING_DIM)
    & ~F.isnan(vector_norm)
    & (F.abs(vector_norm - 1.0) <= 1e-5)
)

worker_check = worker_test_vectors.agg(
    F.count("*").alias("rows_encoded"),
    F.countDistinct("code").alias("unique_codes"),
    F.count(F.when(valid_vector, 1)).alias("valid_vectors"),
).first()

print(f"Закодовано рядків:       {worker_check.rows_encoded}")
print(f"Унікальних штрихкодів:   {worker_check.unique_codes}")
print(f"Векторів 384D з нормою 1: {worker_check.valid_vectors}")

assert (
    worker_check.rows_encoded
    == worker_check.unique_codes
    == worker_check.valid_vectors
    == WORKER_TEST_SIZE
), "Перевірка ембедінгів на Spark-воркерах не пройшла"

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок 3.2.** Для 270 667 унікальних штрихкодів отримано 270 667 унікальних пар «штрихкод × текст». Отже, кожному продукту достатньо побудувати один ембедінг для всіх країн продажу. На тестовій вибірці Spark-воркери успішно побудували 128 із 128 векторів розмірності 384 з одиничною нормою.
# MAGIC
# MAGIC ### 3.3. Побудова та збереження ембедінгів
# MAGIC
# MAGIC Зберігаємо вектори в Delta-таблиці `gold.product_embeddings`. Готовий вектор можна використати повторно, якщо збігаються штрихкод, хеш тексту, назва моделі та її точна ревізія.
# MAGIC
# MAGIC Обробляємо каталог частинами. Після кожної частини записуємо результат у Delta. Зміна країни продажу чи Nutri-Score сама по собі не потребує повторного кодування тексту.

# COMMAND ----------

from delta.tables import DeltaTable
from time import perf_counter

N_SHARDS = 8
ENCODE_PARTITIONS = 4
SHARDS_TO_RUN = range(N_SHARDS)

cache_key = ["code", "text_hash", "model_id", "model_revision"]

current_inputs = (
    embedding_inputs
    .withColumn("model_id", F.lit(MODEL_ID))
    .withColumn("model_revision", F.lit(MODEL_REVISION))
    .withColumn("shard", F.pmod(F.xxhash64("code"), F.lit(N_SHARDS)))
)

target = DeltaTable.forName(spark, EMBEDDINGS_TABLE)
merge_condition = " AND ".join(f"t.{col} = s.{col}" for col in cache_key)

for shard in SHARDS_TO_RUN:
    started = perf_counter()

    saved_keys = (
        spark.table(EMBEDDINGS_TABLE)
        .where(
            (F.col("model_id") == MODEL_ID)
            & (F.col("model_revision") == MODEL_REVISION)
        )
        .select(*cache_key)
    )

    pending = (
        current_inputs
        .where(F.col("shard") == shard)
        .join(saved_keys, on=cache_key, how="left_anti")
        .select("code", "text_hash", "embedding_text")
    )

    n_pending = pending.count()
    if n_pending == 0:
        print(f"Частина {shard + 1}/{N_SHARDS}: усі вектори вже є", flush=True)
        continue

    print(
        f"Частина {shard + 1}/{N_SHARDS}: кодуємо {n_pending:,} продуктів",
        flush=True,
    )

    encoded = (
        pending.repartition(ENCODE_PARTITIONS)
        .mapInPandas(encode_products, schema=embedding_schema)
        .withColumn("model_id", F.lit(MODEL_ID))
        .withColumn("model_revision", F.lit(MODEL_REVISION))
    )

    (
        target.alias("t")
        .merge(encoded.alias("s"), merge_condition)
        .whenNotMatchedInsertAll()
        .execute()
    )

    elapsed_minutes = (perf_counter() - started) / 60
    print(
        f"Частина {shard + 1}/{N_SHARDS}: запис завершено за "
        f"{elapsed_minutes:.1f} хв",
        flush=True,
    )

# COMMAND ----------

expected = (
    current_inputs
    .where(F.col("shard").isin(list(SHARDS_TO_RUN)))
    .select(*cache_key)
)

stored = expected.join(
    spark.table(EMBEDDINGS_TABLE),
    on=cache_key,
    how="inner",
)

check = stored.agg(
    F.count("*").alias("stored_rows"),
    F.countDistinct("code").alias("unique_codes"),
    F.count(F.when(valid_vector, 1)).alias("valid_vectors"),
).first()

n_expected = expected.count()

print(f"Очікуваних продуктів:    {n_expected:,}")
print(f"Рядків у Delta:          {check.stored_rows:,}")
print(f"Унікальних штрихкодів:   {check.unique_codes:,}")
print(f"Коректних векторів 384D: {check.valid_vectors:,}")

assert (
    n_expected == check.stored_rows == check.unique_codes == check.valid_vectors
), "Кількість або якість записаних ембедінгів не пройшла перевірку"

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок 3.3.** Для всіх 270 667 унікальних продуктів побудовано та збережено ембедінги. Перевірка таблиці `gold.product_embeddings` підтвердила унікальність штрихкодів, розмірність 384 та одиничну норму кожного вектора. Під час повторного запуску пайплайн використав уже збережену першу частину.
# MAGIC
# MAGIC ## 4. Пошук здоровіших альтернатив
# MAGIC
# MAGIC ### 4.1. Перевірка top-3 на одній групі сухих сніданків
# MAGIC
# MAGIC Для кожного продукту відбираємо кандидатів у його країні та пошуковій групі. Кандидат повинен мати кращий Nutri-Score або, за однакового Nutri-Score, нижчу відому NOVA. Серед допустимих кандидатів вибираємо до трьох із найбільшою косинусною схожістю.
# MAGIC
# MAGIC На цьому кроці зберігаємо всі значення cosine без мінімального порога. Це дозволяє перевірити повноту пошуку та побачити як сильні, так і слабкі заміни.

# COMMAND ----------

from pyspark.sql import functions as F

TOP_N = 3

cereal_groups = (
    search_products
    .groupBy(*search_key)
    .agg(
        F.count("*").alias("n_total"),
        F.count(
            F.when(F.col("analysis_category") == "breakfast_cereals", 1)
        ).alias("n_cereals"),
    )
    .where(
        (F.col("n_total") == F.col("n_cereals"))
        & F.col("n_total").between(20, 256)
    )
)

pilot_group = (
    refined_group_profile
    .join(cereal_groups.select(*search_key), on=search_key)
    .where(F.col("sources_with_candidate") > 0)
    .orderBy(
        (F.col("country") == "France").desc(),
        F.desc("sources_with_candidate"),
        *search_key,
    )
    .first()
)

assert pilot_group is not None, "Немає групи сухих сніданків заданого розміру"

group_filter = F.lit(True)
for column in search_key:
    group_filter = group_filter & (F.col(column) == pilot_group[column])

# Для кожного коду беремо вектор саме для поточного тексту та ревізії.
saved_vectors = (
    spark.table(EMBEDDINGS_TABLE)
    .where(
        (F.col("model_id") == MODEL_ID)
        & (F.col("model_revision") == MODEL_REVISION)
    )
    .select("code", "text_hash", "embedding")
)

group_pdf = (
    search_products
    .where(group_filter)
    .withColumn("text_hash", F.sha2("embedding_text", 256))
    .join(saved_vectors, on=["code", "text_hash"])
    .select(
        "code", "product_name", "nutriscore_grade",
        "nutriscore_rank", "nova_group", "embedding",
    )
    .orderBy("code")
    .toPandas()
)

assert len(group_pdf) == pilot_group["group_size"], "Розмір групи після join змінився"
assert group_pdf["code"].is_unique, "У групі повторюються штрихкоди"

print("Група:", " / ".join(str(pilot_group[k]) for k in search_key))
print(f"Продуктів: {len(group_pdf)}")
print(f"Очікуваних допустимих пар: {pilot_group['eligible_pairs']:,}")
print(f"Продуктів із кандидатом: {pilot_group['sources_with_candidate']:,}")

# COMMAND ----------

import numpy as np
import pandas as pd

vectors = np.stack(group_pdf["embedding"]).astype(np.float32)
cosine = np.clip(vectors @ vectors.T, -1.0, 1.0)

codes = group_pdf["code"].astype(str).to_numpy()
grades = group_pdf["nutriscore_rank"].to_numpy(dtype=int)
nova = pd.to_numeric(group_pdf["nova_group"], errors="coerce").to_numpy(dtype=float)
valid_nova_mask = np.isin(nova, [1, 2, 3, 4])

# Рядок матриці — вихідний продукт, стовпець — кандидат.
better_grade = grades[None, :] < grades[:, None]
lower_nova_at_same_grade = (
    (grades[None, :] == grades[:, None])
    & valid_nova_mask[:, None]
    & valid_nova_mask[None, :]
    & (nova[None, :] < nova[:, None])
)

eligible_mask = better_grade | lower_nova_at_same_grade

assert not np.diag(eligible_mask).any(), "Знайдено саморекомендацію"
assert int(eligible_mask.sum()) == pilot_group["eligible_pairs"], (
    "Кількість допустимих пар відрізняється від підрахунку секції 2"
)
assert int(eligible_mask.any(axis=1).sum()) == pilot_group["sources_with_candidate"], (
    "Кількість продуктів із кандидатом відрізняється від підрахунку секції 2"
)

rows = []
for i in range(len(group_pdf)):
    candidates = np.flatnonzero(eligible_mask[i])

    # Основний ключ у np.lexsort передається останнім.
    order = np.lexsort((
        codes[candidates],
        grades[candidates],
        -cosine[i, candidates],
    ))

    for rank, j in enumerate(candidates[order[:TOP_N]], start=1):
        rows.append({
            "source_code": codes[i],
            "source_name": group_pdf.at[i, "product_name"],
            "recommended_code": codes[j],
            "recommended_name": group_pdf.at[j, "product_name"],
            "rank": rank,
            "cosine_similarity": float(cosine[i, j]),
            "source_nutriscore": group_pdf.at[i, "nutriscore_grade"],
            "recommended_nutriscore": group_pdf.at[j, "nutriscore_grade"],
            "source_nova": nova[i],
            "recommended_nova": nova[j],
            "improvement_reason": (
                "better_nutriscore" if better_grade[i, j]
                else "same_nutriscore_lower_nova"
            ),
        })

pilot_recommendations = pd.DataFrame(rows)

expected_rows = int(np.minimum(eligible_mask.sum(axis=1), TOP_N).sum())
assert len(pilot_recommendations) == expected_rows

print(f"Допустимих пар перевірено: {int(eligible_mask.sum()):,}")
print(f"Рекомендацій після top-{TOP_N}: {len(pilot_recommendations):,}")
print("Обидва підрахунки збіглися із секцією 2.")

# COMMAND ----------

top1 = pilot_recommendations.query("rank == 1").sort_values(
    ["cosine_similarity", "source_code"],
    ascending=[False, True],
)

preview_columns = [
    "source_name", "recommended_name",
    "source_nutriscore", "recommended_nutriscore",
    "source_nova", "recommended_nova",
    "cosine_similarity", "improvement_reason",
]

print("Три найсильніші top-1 заміни")
display(top1.head(3)[preview_columns].round({"cosine_similarity": 3}))

print("Три найслабші top-1 заміни")
display(top1.tail(3)[preview_columns].round({"cosine_similarity": 3}))

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок 4.1.** У групі французьких шоколадних мюслі знайдено 25 042 допустимі пари. Кількість збіглася з незалежним підрахунком за Nutri-Score та NOVA. Із 251 продукту 249 отримали хоча б одного кандидата (99,20%). Після обмеження до трьох кандидатів на продукт залишилося 733 рекомендації.
# MAGIC
# MAGIC Пілот показав обидва механізми покращення. Для вівсяних шоколадних мюслі знайдено кандидата з Nutri-Score C → A (cosine 0,996). Для хрустких шоколадних мюслі з Nutri-Score A знайдено кандидата з тим самим балом і нижчою NOVA, 3 → 1 (cosine 0,749). Майже однакові назви та відмінності у спеціальних властивостях продуктів врахуємо під час ручної оцінки.
# MAGIC
# MAGIC ### 4.2. Точний пошук блоками
# MAGIC
# MAGIC Обробляємо вихідні продукти блоками по 64 рядки. Для кожного блоку обчислюємо cosine з усіма продуктами тієї самої пошукової групи, застосовуємо правила Nutri-Score/NOVA та зберігаємо до трьох кандидатів на продукт.
# MAGIC
# MAGIC Перевіряємо реалізацію на групі `France × mueslis-with-chocolate`. Порівнюємо з повним перебором штрихкод кожного кандидата, його позицію та значення cosine.

# COMMAND ----------

import numpy as np
import pandas as pd

QUERY_BLOCK_SIZE = 64
RESULT_COLUMNS = [
    "source_code", "recommended_code", "rank", "cosine_similarity"
]

def top_swaps_in_group(pdf, top_n=3, block_size=64):
    """Точний top-N для однієї країни та пошукової групи."""
    rows = []

    if len(pdf) < 2:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    codes = pdf["code"].astype(str).to_numpy()
    grades = pdf["nutriscore_rank"].to_numpy(dtype=int)
    nova = pd.to_numeric(pdf["nova_group"], errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    known_nova = np.isin(nova, [1, 2, 3, 4])
    embeddings = np.stack(pdf["embedding"]).astype(np.float32, copy=False)

    for start in range(0, len(pdf), block_size):
        stop = min(start + block_size, len(pdf))
        scores = embeddings[start:stop] @ embeddings.T
        np.clip(scores, -1.0, 1.0, out=scores)

        source_grades = grades[start:stop, None]
        source_nova = nova[start:stop, None]

        better_grade = grades[None, :] < source_grades
        lower_nova = (
            (grades[None, :] == source_grades)
            & known_nova[start:stop, None]
            & known_nova[None, :]
            & (nova[None, :] < source_nova)
        )
        eligible = better_grade | lower_nova

        for local_i, eligible_row in enumerate(eligible):
            candidates = np.flatnonzero(eligible_row)
            order = np.lexsort((
                codes[candidates],
                grades[candidates],
                -scores[local_i, candidates],
            ))

            for rank, j in enumerate(candidates[order[:top_n]], start=1):
                rows.append((
                    codes[start + local_i],
                    codes[j],
                    rank,
                    float(scores[local_i, j]),
                ))

    return pd.DataFrame.from_records(rows, columns=RESULT_COLUMNS)

# COMMAND ----------

blocked_pilot = top_swaps_in_group(
    group_pdf,
    top_n=TOP_N,
    block_size=QUERY_BLOCK_SIZE,
)

comparison_keys = ["source_code", "rank"]

ranking_check = (
    pilot_recommendations[RESULT_COLUMNS]
    .merge(
        blocked_pilot,
        on=comparison_keys,
        how="outer",
        suffixes=("_reference", "_blocked"),
        indicator=True,
        validate="one_to_one",
    )
)

matched = ranking_check["_merge"].eq("both")
same_candidate = ranking_check["recommended_code_reference"].eq(
    ranking_check["recommended_code_blocked"]
)
score_diff = (
    ranking_check["cosine_similarity_reference"]
    - ranking_check["cosine_similarity_blocked"]
).abs()

mismatches = ranking_check.loc[
    ~matched | ~same_candidate | score_diff.gt(1e-5)
]

print(f"Рекомендацій повним перебором: {len(pilot_recommendations)}")
print(f"Рекомендацій блоками:          {len(blocked_pilot)}")
print(f"Розбіжностей:                  {len(mismatches)}")
print(f"Максимальна різниця cosine:    {score_diff.max():.8f}")

if not mismatches.empty:
    display(mismatches.head(10))

assert mismatches.empty, "Є розбіжності з повним перебором — див. таблицю вище"

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок 4.2.** На групі французьких шоколадних мюслі блоковий пошук відтворив усі 733 рекомендації повного перебору. Для кожного вихідного продукту збіглися штрихкоди кандидатів та їхні позиції в top-3. Максимальна різниця cosine становила 0,00000000 з точністю до восьми знаків.
# MAGIC
# MAGIC ### 4.3. Пошук top-3 для всього каталогу
# MAGIC
# MAGIC Приєднуємо до кожної пари «продукт × країна» збережений ембедінг відповідної версії тексту. Spark розподіляє пошукові групи між воркерами. Усередині кожної групи обчислюємо рекомендації перевіреною блоковою функцією.
# MAGIC
# MAGIC Записуємо top-3 до застосування порога схожості в `gold.product_recommendation_candidates`. Перевіряємо кількість продуктів із рекомендаціями окремо для кожної групи за підрахунками із секції 2.2.

# COMMAND ----------

CANDIDATES_TABLE = f"{CATALOG}.gold.product_recommendation_candidates"

search_input = (
    search_products
    .withColumn("text_hash", F.sha2("embedding_text", 256))
    .join(saved_vectors, on=["code", "text_hash"], how="inner")
    .select(
        *search_key,
        "code",
        "nutriscore_rank",
        "nova_group",
        "embedding",
    )
)

# Після join кожна пара «продукт × країна» повинна мати рівно один вектор.
input_check = search_input.agg(
    F.count("*").alias("rows"),
    F.countDistinct("country", "code").alias("unique_product_country"),
).first()

expected_input = refined_group_profile.agg(F.sum("group_size")).first()[0]

print(f"Очікуваних пар продукт × країна: {expected_input:,}")
print(f"Рядків після join:               {input_check.rows:,}")
print(f"Унікальних пар після join:       {input_check.unique_product_country:,}")

assert input_check.rows == input_check.unique_product_country == expected_input, (
    "Після приєднання ембедінгів змінилася кількість пар продукт × країна"
)

# COMMAND ----------

from time import perf_counter

candidate_schema = """
    country STRING,
    fine_key STRING,
    search_category STRING,
    source_code STRING,
    recommended_code STRING,
    rank INT,
    cosine_similarity DOUBLE
"""

def recommend_group(key, pdf):
    result = top_swaps_in_group(
        pdf,
        top_n=TOP_N,
        block_size=QUERY_BLOCK_SIZE,
    )

    for column, value in zip(search_key, key):
        result[column] = value

    return result[search_key + RESULT_COLUMNS]

started = perf_counter()

candidates = (
    search_input
    .groupBy(*search_key)
    .applyInPandas(recommend_group, schema=candidate_schema)
    .withColumn("input_delta_version", F.lit(input_version))
    .withColumn("model_revision", F.lit(MODEL_REVISION))
)

(
    candidates.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable(CANDIDATES_TABLE)
)

print(f"Таблиця: {CANDIDATES_TABLE}")
print(f"Час пошуку та запису: {(perf_counter() - started) / 60:.1f} хв")

# COMMAND ----------

stored_candidates = spark.table(CANDIDATES_TABLE)

per_source = (
    stored_candidates
    .groupBy(*search_key, "source_code")
    .agg(
        F.count("*").alias("n_recommendations"),
        F.countDistinct("recommended_code").alias("n_unique_candidates"),
        F.countDistinct("rank").alias("n_unique_ranks"),
        F.min("rank").alias("min_rank"),
        F.max("rank").alias("max_rank"),
    )
)

actual_by_group = (
    per_source.groupBy(*search_key)
    .agg(F.count("*").alias("actual_sources"))
)

group_mismatches = (
    refined_group_profile
    .select(*search_key, "sources_with_candidate")
    .join(actual_by_group, on=search_key, how="full")
    .fillna(0, subset=["actual_sources"])
    .where(
        F.col("sources_with_candidate").isNull()
        | (F.col("sources_with_candidate") != F.col("actual_sources"))
    )
)

bad_ranking = (
    (F.col("n_recommendations") > TOP_N)
    | (F.col("n_unique_candidates") != F.col("n_recommendations"))
    | (F.col("n_unique_ranks") != F.col("n_recommendations"))
    | (F.col("min_rank") != 1)
    | (F.col("max_rank") != F.col("n_recommendations"))
)

summary = per_source.agg(
    F.count("*").alias("sources"),
    F.sum("n_recommendations").alias("recommendations"),
    F.count(F.when(bad_ranking, 1)).alias("invalid_rankings"),
).first()

expected_sources = refined_group_profile.agg(
    F.sum("sources_with_candidate")
).first()[0]

n_group_mismatches = group_mismatches.count()

print(f"Рядків рекомендацій:             {summary.recommendations:,}")
print(f"Продукт × країна з рекомендацією: {summary.sources:,} / {expected_sources:,}")
print(f"Груп із розбіжностями:           {n_group_mismatches}")
print(f"Некоректних наборів top-3:       {summary.invalid_rankings}")
print(f"Coverage до порога cosine:       {100 * summary.sources / expected_input:.2f}%")

if n_group_mismatches:
    display(group_mismatches.limit(10))

assert summary.sources == expected_sources
assert n_group_mismatches == 0
assert summary.invalid_rankings == 0

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок 4.3.** Для 310 347 пар «продукт × країна» виконано точний пошук блоками. За 0,4 хв пошуку та запису отримано 730 694 рекомендації для 261 025 пар. У всіх пошукових групах кількість продуктів із кандидатом збіглася з попереднім підрахунком. Перевірки рангів і повторів кандидатів пройдено.
# MAGIC
# MAGIC До застосування порога схожості coverage становить 84,11% серед продуктів, допущених до ML, і 47,00% серед усіх пар «продукт × країна» в Gold.
# MAGIC
# MAGIC ## 5. Оцінка якості рекомендацій
# MAGIC
# MAGIC ### 5.1. Як поріг схожості впливає на покриття?
# MAGIC
# MAGIC Для кожного вихідного продукту в конкретній країні беремо його найсхожішу допустиму заміну (`rank = 1`). Якщо вона проходить поріг cosine, продукт має хоча б одну рекомендацію для дашборду.
# MAGIC
# MAGIC Порівнюємо coverage за двома знаменниками: усі придатні для ML пари «продукт × країна» та весь каталог Gold. Окремо вимірюємо, скільки рекомендацій з усіх трьох позицій проходять кожен поріг.

# COMMAND ----------

thresholds = [0.00, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

catalog_total = profile.select("catalog_product_country").first()[0]
ml_total = expected_input

scores = stored_candidates.select("rank", "cosine_similarity")
top1_scores = scores.where(F.col("rank") == 1)

quantiles = [0.05, 0.25, 0.50, 0.75, 0.95]
top1_quantiles = top1_scores.approxQuantile(
    "cosine_similarity", quantiles, 0.001
)

print("Розподіл cosine серед top-1")
for q, value in zip(quantiles, top1_quantiles):
    print(f"p{int(q * 100):02d}: {value:.3f}")

# Базовий рядок без порога включає також можливі від’ємні cosine.
aggregations = [
    F.count("*").alias("rows_all"),
    F.count(F.when(F.col("rank") == 1, 1)).alias("sources_all"),
]

for i, threshold in enumerate(thresholds):
    passes = F.col("cosine_similarity") >= threshold
    aggregations.extend([
        F.count(F.when(passes, 1)).alias(f"rows_{i}"),
        F.count(F.when(passes & (F.col("rank") == 1), 1)).alias(f"sources_{i}"),
    ])

counts = scores.agg(*aggregations).first().asDict()

def coverage_row(label, n_sources, n_rows):
    return {
        "threshold": label,
        "sources_with_recommendation": n_sources,
        "recommendation_rows": n_rows,
        "coverage_ml_pct": round(100 * n_sources / ml_total, 2),
        "coverage_catalog_pct": round(100 * n_sources / catalog_total, 2),
    }

coverage_rows = [
    coverage_row("без порога", counts["sources_all"], counts["rows_all"])
]

for i, threshold in enumerate(thresholds):
    coverage_rows.append(
        coverage_row(f"{threshold:.2f}", counts[f"sources_{i}"], counts[f"rows_{i}"])
    )

coverage_by_threshold = pd.DataFrame(coverage_rows)
display(coverage_by_threshold)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5.2. Ручна перевірка взаємозамінності
# MAGIC
# MAGIC Переглядаємо top-1 рекомендації з різних діапазонів cosine. Для кожної пари оцінюємо, чи може покупець використати рекомендований продукт із тією самою метою. Враховуємо тип продукту, смак і явно зазначені властивості, наприклад «без цукру» або «з високим вмістом білка».
# MAGIC
# MAGIC Для вибору порога використовуємо калібрувальну вибірку. Частину штрихкодів заздалегідь відкладаємо для незалежної фінальної перевірки. Усі країни продажу одного вихідного штрихкоду належать до однієї частини.

# COMMAND ----------

from pyspark.sql.window import Window

product_labels = features.select(
    "country", "code", "product_name", "analysis_category",
    "nutriscore_grade", "nova_group",
)

source_labels = product_labels.select(
    "country",
    F.col("code").alias("source_code"),
    "analysis_category",
    F.col("product_name").alias("source_name"),
    F.col("nutriscore_grade").alias("source_grade"),
    F.col("nova_group").alias("source_nova"),
)

candidate_labels = product_labels.select(
    "country",
    F.col("code").alias("recommended_code"),
    F.col("product_name").alias("recommended_name"),
    F.col("nutriscore_grade").alias("recommended_grade"),
    F.col("nova_group").alias("recommended_nova"),
)

# Кожен п'ятий хеш-бакет відкладаємо для фінальної перевірки.
review_pool = (
    stored_candidates
    .where(F.col("rank") == 1)
    .withColumn("split_bucket", F.pmod(F.xxhash64("source_code"), F.lit(5)))
    .where(F.col("split_bucket") != 0)
    .join(source_labels, ["country", "source_code"])
    .withColumn(
        "cosine_band",
        F.when(F.col("cosine_similarity") < 0.70, "1. <0.70")
         .when(F.col("cosine_similarity") < 0.75, "2. 0.70–<0.75")
         .when(F.col("cosine_similarity") < 0.80, "3. 0.75–<0.80")
         .when(F.col("cosine_similarity") < 0.85, "4. 0.80–<0.85")
         .otherwise("5. ≥0.85"),
    )
    .withColumn("sample_order", F.xxhash64("country", "source_code", "recommended_code"))
)

# Спочатку беремо по одній парі з категорії, потім — до трьох категорій на діапазон.
within_category = Window.partitionBy("cosine_band", "analysis_category").orderBy(
    "sample_order", "country", "source_code"
)
within_band = Window.partitionBy("cosine_band").orderBy(
    "sample_order", "country", "source_code"
)

review_sample = (
    review_pool
    .withColumn("category_row", F.row_number().over(within_category))
    .where(F.col("category_row") == 1)
    .withColumn("band_row", F.row_number().over(within_band))
    .where(F.col("band_row") <= 3)
    .join(candidate_labels, ["country", "recommended_code"])
    .withColumn("review_id", F.concat_ws("-", "cosine_band", "band_row"))
    .select(
        "review_id", "cosine_band", "country", "analysis_category",
        "source_name", "recommended_name", "source_grade", "recommended_grade",
        "source_nova", "recommended_nova",
        F.round("cosine_similarity", 3).alias("cosine"),
    )
    .orderBy("review_id")
)

display(review_sample)

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок 5.1–5.2.** Медіана cosine серед top-1 рекомендацій становить 0,850. Для першої версії обрано робочий поріг 0,80. За нього 187 472 пари «продукт × країна» отримують хоча б одну заміну. Coverage становить 60,41% серед придатних для ML і 33,76% від усього каталогу. До трьох позицій на продукт дають загалом 472 602 рекомендації.
# MAGIC
# MAGIC У калібрувальній вибірці модель знайшла заміну несолодкому мигдальному напою на інший несолодкий мигдальний напій із нижчою NOVA (cosine 0,824). Серед слабших пар трапилася заміна кетчупу на гірчицю (0,743). Водночас поріг відсікає й окремі доречні пари, зокрема два види тушкованої шинки (0,672).
# MAGIC
# MAGIC ### 5.3. Незалежна перевірка top-1 після вибору порога
# MAGIC
# MAGIC Фіксуємо поріг 0,80 і відбираємо 30 top-1 рекомендацій із раніше відкладених штрихкодів. Одиниця оцінки — рекомендація для конкретного продукту в конкретній країні. Під час оцінювання приховуємо cosine та показники покращення, щоб вони не впливали на судження про взаємозамінність.

# COMMAND ----------

MIN_COSINE = 0.80
HOLDOUT_SIZE = 30

holdout_selected = (
    stored_candidates
    .where(
        (F.col("rank") == 1)
        & (F.col("cosine_similarity") >= MIN_COSINE)
        & (F.pmod(F.xxhash64("source_code"), F.lit(5)) == 0)
    )
    .withColumn(
        "review_order",
        F.xxhash64(F.lit("holdout-review-v1"), "country", "source_code"),
    )
    .orderBy("review_order", "country", "source_code")
    .limit(HOLDOUT_SIZE)
)

def review_details(prefix):
    return features.select(
        "country",
        F.col("code").alias(f"{prefix}_code"),
        F.col("product_name").alias(f"{prefix}_name"),
        F.col("brands").alias(f"{prefix}_brand"),
        F.substring("ingredients_text", 1, 180).alias(f"{prefix}_ingredients"),
    )

holdout_review = (
    holdout_selected
    .join(review_details("source"), ["country", "source_code"])
    .join(review_details("recommended"), ["country", "recommended_code"])
    .orderBy("review_order", "country", "source_code")
    .toPandas()
)

assert len(holdout_review) == HOLDOUT_SIZE
assert not holdout_review.duplicated(["country", "source_code"]).any()

holdout_review.insert(0, "review_id", range(1, HOLDOUT_SIZE + 1))

display(holdout_review[[
    "review_id", "country",
    "source_name", "recommended_name",
    "source_brand", "recommended_brand",
    "source_ingredients", "recommended_ingredients",
]])

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок 5.3.** Для фіксованого порога cosine ≥ 0,80 проведено AI-assisted оцінку 30 top-1 рекомендацій із відкладеної вибірки. За назвами, брендами та фрагментами складу 15 замін оцінено як доречні (50%), 12 як сумнівні (40%) і 3 як недоречні (10%).
# MAGIC
# MAGIC Модель знаходить взаємозамінні товари з різномовними описами. Наприклад, для ананасового соку знайдено інший 100% ананасовий сік. Серед причин сумніву — зміна характерного смаку, форми подачі або відсутність підтвердження важливої властивості. Так, для вівсяного напою з позначкою `Sin Gluten` модель запропонувала інший вівсяний напій, опис якого не підтверджує цю властивість.
# MAGIC
# MAGIC Поріг 0,80 забезпечує 60,41% coverage серед придатних пар «продукт × країна». Оцінка 50% стосується частки явно доречних замін серед 30 переглянутих top-1, які пройшли поріг.

# COMMAND ----------

review_labels = [
    (1, "Jodekoek cacao", "uncertain"),
    (2, "Lardons de jambon de Bayonne", "suitable"),
    (3, "Bebida De avena Sin Gluten Bio", "uncertain"),
    (4, "Fin 70% Noir intense", "suitable"),
    (5, "Crunchies original", "uncertain"),
    (6, "Salziges, Riffels Naturell", "uncertain"),
    (7, "La Classique chèvre lardons", "suitable"),
    (8, "Brandnetel", "uncertain"),
    (9, "Truffes Fantaisie tarte citron", "uncertain"),
    (10, "Légumes 'Apéro' tomates séchées", "uncertain"),
    (11, "Indian Delhi Butter Chicken", "uncertain"),
    (12, "Grand Suisse", "suitable"),
    (13, "Ragù con Speck", "suitable"),
    (14, "Tartelettes citron meringuées", "suitable"),
    (15, "Lait Amandes Caramélisées avec une pointe de sel", "uncertain"),
    (16, "Cake à l'écorce d'oranges", "suitable"),
    (17, "Bûche roulée pur beurre vanille", "uncertain"),
    (18, "Bisocotti gran giorno", "suitable"),
    (19, "Mini muffins traditionnel", "uncertain"),
    (20, "Spécialité laitière nature", "suitable"),
    (21, "Chocolat Villars Noir 70% Sans sucre ajouté 100g", "unsuitable"),
    (22, "Pur jus d'orange", "suitable"),
    (23, "Joghurt mild Stracciatella", "suitable"),
    (24, "Solo", "unsuitable"),
    (25, "Pasta Fresca all'Uovo Ripiena Tortellini alla Carne", "suitable"),
    (26, "Schokorosinen", "suitable"),
    (27, "Pineaple juice", "suitable"),
    (28, "Jambon de Bayonne", "uncertain"),
    (29, "Volvic Juicy Erdbeere 33cl PET", "unsuitable"),
    (30, "Pink graperfruit", "suitable"),
]

labels_pdf = pd.DataFrame(
    review_labels, columns=["review_id", "source_name", "review_label"]
)

# Мітки нижче описують саме оцінений знімок і модель.
assert input_version == 1
assert MODEL_REVISION == "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"

review_artifact = holdout_review.merge(
    labels_pdf,
    on=["review_id", "source_name"],
    how="left",
    validate="one_to_one",
)

assert len(review_artifact) == 30
assert review_artifact["review_label"].notna().all(), "Вибірка змінилася"

review_artifact["review_method"] = "ai_assisted_product_description_review"

review_summary = (
    review_artifact["review_label"]
    .value_counts()
    .reindex(["suitable", "uncertain", "unsuitable"], fill_value=0)
    .rename_axis("review_label")
    .reset_index(name="n_pairs")
)
review_summary["share_pct"] = (
    100 * review_summary["n_pairs"] / len(review_artifact)
).round(1)

display(review_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5.4. Покращення Nutri-Score та NOVA серед top-1 рекомендацій
# MAGIC
# MAGIC Для кожної пари «продукт × країна» беремо першу рекомендацію, яка пройшла поріг 0,80. Вимірюємо зміну Nutri-Score у кількості класів (наприклад, D → B = +2). Для NOVA використовуємо тільки пари, де обидва значення відомі та лежать у межах 1–4.
# MAGIC
# MAGIC Окремо рахуємо випадки, коли Nutri-Score покращився, а NOVA зросла. Це показує наслідок обраного правила, за яким Nutri-Score має пріоритет.

# COMMAND ----------

top1_health = (
    stored_candidates
    .where((F.col("rank") == 1) & (F.col("cosine_similarity") >= MIN_COSINE))
    .join(source_labels, ["country", "source_code"])
    .join(candidate_labels, ["country", "recommended_code"])
)

# Та сама шкала, що в Gold: A=1, B=2, C=3, D=4, E=5.
grade_rank = F.create_map(
    *[F.lit(x) for grade, rank in zip("abcde", range(1, 6)) for x in (grade, rank)]
)

top1_health = (
    top1_health
    .withColumn(
        "nutriscore_gain",
        grade_rank[F.lower("source_grade")] - grade_rank[F.lower("recommended_grade")],
    )
    .withColumn(
        "nova_gain",
        F.when(
            F.col("source_nova").isin(1, 2, 3, 4)
            & F.col("recommended_nova").isin(1, 2, 3, 4),
            F.col("source_nova").cast("int") - F.col("recommended_nova").cast("int"),
        ),
    )
)

better_grade = F.col("nutriscore_gain") > 0
nova_only = (F.col("nutriscore_gain") == 0) & (F.col("nova_gain") > 0)

health_summary = top1_health.agg(
    F.count("*").alias("top1_pairs"),
    F.count(F.when(better_grade, 1)).alias("better_nutriscore"),
    F.count(F.when(nova_only, 1)).alias("same_grade_lower_nova"),
    F.round(F.avg("nutriscore_gain"), 3).alias("mean_nutriscore_gain"),
    F.count("nova_gain").alias("pairs_with_known_nova"),
    F.round(F.avg("nova_gain"), 3).alias("mean_nova_gain_when_known"),
    F.count(F.when(better_grade & (F.col("nova_gain") < 0), 1))
     .alias("better_grade_but_higher_nova"),
).first()

assert health_summary.top1_pairs == 187472
assert (
    health_summary.better_nutriscore + health_summary.same_grade_lower_nova
    == health_summary.top1_pairs
), "Є рекомендації, які не відповідають правилу покращення"

display(pd.DataFrame([health_summary.asDict()]))

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок 5.4.** Серед 187 472 top-1 рекомендацій із cosine ≥ 0,80 у 142 259 випадках (75,88%) кандидат має кращий Nutri-Score. Ще у 45 213 випадках (24,12%) Nutri-Score однаковий, а кандидат має нижчу NOVA. Середнє покращення Nutri-Score становить 0,93 класу.
# MAGIC
# MAGIC Для 180 407 пар відомі обидві оцінки NOVA. У середньому група NOVA знижується на 0,269. Водночас у 14 158 парах кращий Nutri-Score поєднується з вищою NOVA, тому дашборд показує обидва показники для вихідного й рекомендованого продукту.
# MAGIC
# MAGIC **Відповідь на дослідницьке питання 3.** За обраним правилом система знаходить заміну для 60,41% придатних пар «продукт × країна», або 33,76% усього каталогу. У відкладеній вибірці з 30 top-1 рекомендацій 15 замін оцінено як доречні, 12 як сумнівні та 3 як недоречні за AI-assisted переглядом описів. Отже, система знаходить практичні заміни, але навіть за cosine ≥ 0,80 частині пар потрібна додаткова перевірка смаку, формату або спеціальних властивостей продукту.
# MAGIC
# MAGIC ## 6. Публікація рекомендацій і логування в MLflow
# MAGIC
# MAGIC У `gold.product_recommendations` записуємо до трьох рекомендацій із cosine ≥ 0,80 на кожну пару «продукт × країна». Рядок містить назви продуктів, ранг, схожість, оцінки до й після, причину відбору та вміст цукру на 100 г.
# MAGIC
# MAGIC В MLflow зберігаємо ревізію моделі, версію вхідної таблиці, параметри пошуку, метрики покриття й покращення, результати відкладеної оцінки та приклади замін. Поле `mlflow_run_id` пов’язує рядки дашборду з відповідним запуском.

# COMMAND ----------

RECOMMENDATIONS_TABLE = f"{CATALOG}.gold.product_recommendations"

def dashboard_product_fields(prefix):
    return features.select(
        "country",
        F.col("code").alias(f"{prefix}_code"),
        F.col("product_name").alias(f"{prefix}_name"),
        F.col("brands").alias(f"{prefix}_brand"),
        F.upper("nutriscore_grade").alias(f"{prefix}_nutriscore"),
        F.col("nutriscore_rank").alias(f"{prefix}_nutriscore_rank"),
        F.when(
            F.col("nova_group").isin(1, 2, 3, 4),
            F.col("nova_group").cast("int"),
        ).alias(f"{prefix}_nova"),
        F.col("sugars_100g").alias(f"{prefix}_sugars_100g"),
        F.col("analysis_category").alias(f"{prefix}_category"),
    )

accepted = stored_candidates.where(F.col("cosine_similarity") >= MIN_COSINE)

dashboard_rows = (
    accepted
    .join(dashboard_product_fields("source"), ["country", "source_code"])
    .join(dashboard_product_fields("recommended"), ["country", "recommended_code"])
    .withColumnRenamed("source_category", "analysis_category")
    .withColumn(
        "nutriscore_gain",
        F.col("source_nutriscore_rank") - F.col("recommended_nutriscore_rank"),
    )
    .withColumn("nova_gain", F.col("source_nova") - F.col("recommended_nova"))
    .withColumn(
        "improvement_reason",
        F.when(F.col("nutriscore_gain") > 0, "better_nutriscore")
         .when(
             (F.col("nutriscore_gain") == 0) & (F.col("nova_gain") > 0),
             "same_nutriscore_lower_nova",
         ),
    )
    .drop("source_nutriscore_rank", "recommended_nutriscore_rank")
)

publication_check = dashboard_rows.agg(
    F.count("*").alias("rows"),
    F.countDistinct("country", "source_code").alias("sources"),
    F.countDistinct("country", "source_code", "rank").alias("rank_keys"),
    F.countDistinct("country", "source_code", "recommended_code").alias("pair_keys"),
    F.count(F.when(F.col("improvement_reason").isNull(), 1)).alias("invalid_reason"),
    F.count(F.when(F.col("source_code") == F.col("recommended_code"), 1)).alias("self_pairs"),
).first()

assert publication_check.rows == accepted.count(), "Join змінив кількість рекомендацій"
assert publication_check.sources == health_summary.top1_pairs
assert publication_check.rank_keys == publication_check.pair_keys == publication_check.rows
assert publication_check.invalid_reason == publication_check.self_pairs == 0

display(pd.DataFrame([publication_check.asDict()]))

# COMMAND ----------

import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow

with mlflow.start_run(run_name=f"healthier-swaps-gold-v{input_version}") as run:
    run_id = run.info.run_id

    mlflow.log_params({
        "features_table": FEATURES_TABLE,
        "input_delta_version": input_version,
        "embedding_model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "embedding_dim": EMBEDDING_DIM,
        "top_n": TOP_N,
        "min_cosine": MIN_COSINE,
        "query_block_size": QUERY_BLOCK_SIZE,
        "search_rule": "country + fine_key; split groceries by analysis_category",
        "review_method": "AI-assisted review of held-out top-1 descriptions",
    })

    review_shares = review_artifact["review_label"].value_counts(normalize=True)

    mlflow.log_metrics({
        "published_recommendations": publication_check.rows,
        "sources_with_recommendation": publication_check.sources,
        "coverage_ml": publication_check.sources / ml_total,
        "coverage_catalog": publication_check.sources / catalog_total,
        "top1_better_nutriscore": health_summary.better_nutriscore,
        "top1_same_grade_lower_nova": health_summary.same_grade_lower_nova,
        "top1_mean_nutriscore_gain": health_summary.mean_nutriscore_gain,
        "top1_pairs_with_known_nova": health_summary.pairs_with_known_nova,
        "top1_mean_nova_gain_when_known": health_summary.mean_nova_gain_when_known,
        "top1_better_grade_but_higher_nova": health_summary.better_grade_but_higher_nova,
        "holdout_review_size": len(review_artifact),
        "holdout_suitable_share": float(review_shares.get("suitable", 0)),
        "holdout_uncertain_share": float(review_shares.get("uncertain", 0)),
        "holdout_unsuitable_share": float(review_shares.get("unsuitable", 0)),
    })

    mlflow.log_metrics({
        f"top1_cosine_p{int(q * 100):02d}": float(value)
        for q, value in zip(quantiles, top1_quantiles)
    })

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        coverage_by_threshold.to_csv(folder / "coverage_by_threshold.csv", index=False)
        review_artifact.to_csv(folder / "holdout_review.csv", index=False)

        # Додаємо до прикладів саме ті оцінки до/після, які побачить покупець.
        example_keys = review_artifact.loc[
            review_artifact["review_id"].isin([27, 29]),
            ["country", "source_code", "recommended_code", "review_label"],
        ]
        examples = (
            dashboard_rows
            .join(
                spark.createDataFrame(example_keys),
                ["country", "source_code", "recommended_code"],
            )
            .select(
                "country", "source_name", "recommended_name", "review_label",
                "source_nutriscore", "recommended_nutriscore",
                "source_nova", "recommended_nova",
                "source_sugars_100g", "recommended_sugars_100g",
                "cosine_similarity", "improvement_reason",
            )
            .toPandas()
        )
        examples.to_csv(folder / "before_after_examples.csv", index=False)

        curve = coverage_by_threshold.query("threshold != 'без порога'").copy()
        curve["threshold_value"] = curve["threshold"].astype(float)

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(curve["threshold_value"], curve["coverage_ml_pct"],
                marker="o", label="Серед придатних для ML")
        ax.plot(curve["threshold_value"], curve["coverage_catalog_pct"],
                marker="o", label="Серед усього каталогу")
        ax.axvline(MIN_COSINE, color="gray", linestyle="--", label="Обраний поріг")
        ax.set(xlabel="Мінімальний cosine", ylabel="Coverage, %",
               title="Як поріг схожості впливає на покриття")
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / "coverage_by_threshold.png", dpi=160)
        plt.close(fig)

        mlflow.log_artifacts(str(folder), artifact_path="evaluation")

    (
        dashboard_rows
        .withColumn("mlflow_run_id", F.lit(run_id))
        .withColumn("generated_at", F.current_timestamp())
        .write.format("delta")
        .mode("overwrite")
        .saveAsTable(RECOMMENDATIONS_TABLE)
    )

    published_count = (
        spark.table(RECOMMENDATIONS_TABLE)
        .where(F.col("mlflow_run_id") == run_id)
        .count()
    )
    assert published_count == publication_check.rows
    mlflow.set_tag("published_table", RECOMMENDATIONS_TABLE)

print(f"Gold: {RECOMMENDATIONS_TABLE}")
print(f"Опубліковано рекомендацій: {published_count:,}")
print(f"MLflow run ID: {run_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок 6.** У `workspace.gold.product_recommendations` опубліковано 472 602 рекомендації для 187 472 пар «продукт × країна». Кожен вихідний продукт має до трьох альтернатив у своїй країні. Перевірки підтвердили унікальність рангів і кандидатів, відсутність саморекомендацій та відповідність кожної пари правилу Nutri-Score/NOVA.
# MAGIC
# MAGIC **Результат для покупця.** За порога cosine ≥ 0,80 рекомендацію отримали 60,41% придатних для моделі пар, або 33,76% усього каталогу. Серед перших рекомендацій 75,88% пропонують кращий Nutri-Score, а 24,12% — нижчу NOVA за однакового Nutri-Score. Середнє покращення становить 0,93 класу Nutri-Score.
# MAGIC
# MAGIC **Обмеження.** У відкладеній вибірці з 30 перших рекомендацій AI-assisted перевірка за назвами, брендами та фрагментами складу визначила 15 доречних, 12 сумнівних і 3 недоречні заміни. Найчастіше додаткової перевірки потребують смак, формат продукту та спеціальні властивості, як-от позначка «без глютену».
# MAGIC
# MAGIC **Відтворюваність.** Вхідна Delta-версія — `1`. Параметри, метрики й артефакти оцінки пов’язані з MLflow run `d52aac0a8e0d463997411fbb6ab9eaa0`.