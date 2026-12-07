# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # config
# MAGIC
# MAGIC Спільні налаштування проєкту. Підключається в інших ноутбуках через:
# MAGIC ```
# MAGIC %run ./config
# MAGIC ```
# MAGIC
# MAGIC Усі рішення тут обґрунтовано в `02_eda`:
# MAGIC - **Країни:** 8 європейських країн, у яких кожна група категорій має ≥ 150 придатних продуктів
# MAGIC   (придатний = Nutri-Score a–e + цукор, сіль, жир і насичені жири на 100 г).
# MAGIC - **Категорії:** 27 груп середнього рівня таксономії Open Food Facts за критерієм:
# MAGIC   упаковані оброблені продукти, склад яких залежить від рецептури виробника,
# MAGIC   з вибором між брендами і достатньою кількістю даних. Необроблені продукти
# MAGIC   (свіже м'ясо, риба, олія, горіхи, овочі, мед, кава, чай) свідомо не включені.
# MAGIC - **Правила очистки** для silver — `QUALITY_RULES` нижче.

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window

# ---------- Шляхи ----------
CATALOG  = "workspace"
RAW_PATH = f"/Volumes/{CATALOG}/bronze/raw"
RAW_FULL = f"{RAW_PATH}/full/food.parquet"
RAW_DELTA_DIR = f"{RAW_PATH}/delta"

BRONZE_TABLE        = f"{CATALOG}.bronze.products"
INGEST_LOG_TABLE    = f"{CATALOG}.bronze.ingest_log"
SILVER_TABLE        = f"{CATALOG}.silver.products"
SILVER_SAMPLE_TABLE = f"{CATALOG}.silver.products_sample"

# ---------- Країни ----------
EU_COUNTRIES = [
    "en:france", "en:germany", "en:spain", "en:italy",
    "en:united-kingdom", "en:belgium", "en:switzerland", "en:netherlands",
]

# ---------- Групи категорій для аналізу ----------
# Порядок важливий: якщо продукт підходить під кілька груп, береться ПЕРША.
# Специфічні групи стоять раніше за широкі; ready_meals — остання.
ANALYSIS_GROUPS = [
    ("yogurts",           ["en:yogurts"]),
    ("ice_creams",        ["en:ice-creams-and-sorbets"]),
    ("dairy_desserts",    ["en:dairy-desserts"]),
    ("plant_based_milks", ["en:plant-based-milk-alternatives"]),
    ("breakfast_cereals", ["en:breakfast-cereals"]),
    ("biscuits",          ["en:biscuits"]),
    ("cakes",             ["en:cakes"]),
    ("pastries",          ["en:viennoiseries", "en:pastries"]),
    ("chocolates",        ["en:chocolates"]),
    ("bars",              ["en:bars", "en:cereal-bars"]),
    ("confectionery",     ["en:candies", "en:confectioneries"]),
    ("crisps",            ["en:crisps"]),
    ("crackers",          ["en:crackers-appetizers"]),
    ("sweet_spreads",     ["en:sweet-spreads"]),
    ("juices",            ["en:juices-and-nectars"]),
    ("soft_drinks",       ["en:sodas", "en:iced-teas", "en:energy-drinks",
                           "en:sweetened-beverages"]),
    ("cheeses",           ["en:cheeses"]),
    ("breads",            ["en:breads"]),
    ("prepared_meats",    ["en:prepared-meats"]),
    ("meat_analogues",    ["en:meat-analogues"]),
    ("salted_spreads",    ["en:salted-spreads"]),   
    ("pastas",            ["en:pastas"]),
    ("pizzas",            ["en:pizzas"]),
    ("soups",             ["en:soups"]),
    ("prepared_salads",   ["en:prepared-salads"]),
    ("sauces",            ["en:sauces"]),
    ("ready_meals",       ["en:meals"]),            # найширша — остання
]
ALL_CATEGORY_TAGS = sorted({t for _, tags in ANALYSIS_GROUPS for t in tags})

# Необроблені одноінгредієнтні продукти: без рецептури, часто без таблиці поживності
EXCLUDE_TAGS = ["en:honeys"]

# ---------- Нутрієнти й Nutri-Score ----------
KEY_NUTRIENTS = {            # назва в nutriments -> назва колонки
    "sugars":        "sugars_100g",
    "salt":          "salt_100g",
    "fat":           "fat_100g",
    "saturated-fat": "sat_fat_100g",
}
EXTRA_NUTRIENTS = {
    "energy-kcal":   "energy_kcal_100g",
    "carbohydrates": "carbs_100g",
    "proteins":      "proteins_100g",
    "fiber":         "fiber_100g",
    "sodium":        "sodium_100g",
}
ALL_NUTRIENTS = {**KEY_NUTRIENTS, **EXTRA_NUTRIENTS}
VALID_NUTRISCORE = ["a", "b", "c", "d", "e"]

# Мінімум продуктів у клітинці «країна × група» для порівнянь
MIN_PRODUCTS_PER_CELL = 100

# COMMAND ----------

# ---------- Допоміжні функції ----------

def array_overlap_with(col_name, values):
    """True, якщо масив-колонка містить хоча б одне значення зі списку."""
    return F.arrays_overlap(F.col(col_name), F.array(*[F.lit(v) for v in values]))

def nutrient_100g(name):
    """Значення нутрієнта на 100 г з масиву nutriments (NULL, якщо немає)."""
    return F.expr(f"get(filter(nutriments, x -> x.name = '{name}'), 0).`100g`")

def main_text(col_name):
    """Текст з масиву {lang, text}: спершу lang='main', інакше перший елемент."""
    return F.coalesce(
        F.expr(f"get(filter({col_name}, x -> x.lang = 'main'), 0).text"),
        F.expr(f"get({col_name}, 0).text"),
    )

def analysis_category_col():
    """Одна група аналізу на продукт за порядком ANALYSIS_GROUPS; мед та ін. — NULL."""
    grp = F.lit(None).cast("string")
    for name, tags in reversed(ANALYSIS_GROUPS):
        grp = F.when(array_overlap_with("categories_tags", tags), name).otherwise(grp)
    return F.when(array_overlap_with("categories_tags", EXCLUDE_TAGS), F.lit(None)).otherwise(grp)

def fine_category_col():
    """Вузька категорія від Open Food Facts — для рекомендатора."""
    return F.lower(F.trim(F.col("compared_to_category")))

def filter_scope(df):
    """Обрізання до вибраних країн і категорій (для bronze і дельт). Працює на сирій схемі."""
    return (df.filter(array_overlap_with("countries_tags", EU_COUNTRIES))
              .filter(array_overlap_with("categories_tags", ALL_CATEGORY_TAGS)))

def flatten_products(df):
    """Сира схема Parquet-дампу -> плоскі колонки, з якими працюють EDA і silver."""
    return df.select(
        "code",
        main_text("product_name").alias("name"),
        "brands",
        "quantity",
        main_text("ingredients_text").alias("ingredients"),
        "countries_tags",
        "categories_tags",
        analysis_category_col().alias("analysis_category"),
        fine_category_col().alias("fine_category"),
        "nutriscore_grade", "nutriscore_score", "nova_group",
        "nutrition_data_per", "obsolete", "completeness",
        "data_quality_errors_tags", "last_modified_t",
        *[nutrient_100g(k).alias(v) for k, v in ALL_NUTRIENTS.items()],
    )

def dedup_latest(df):
    """Один рядок на code — з найновішим last_modified_t."""
    w = Window.partitionBy("code").orderBy(F.col("last_modified_t").desc_nulls_last())
    return df.withColumn("_rn", F.row_number().over(w)).filter("_rn = 1").drop("_rn")

# COMMAND ----------

# ---------- Правила очистки (silver) ----------
# Кожне правило — умова, яку продукт має ВИКОНАТИ, щоб лишитися.
# Порядок = порядок застосування у воронці в 02_eda.

TOL = 0.5                               # допуск на округлення, г
SALT_HIGH_ALLOWED_GROUPS = ["sauces", "soups"]   # соєвий соус, бульйони — сіль > 25 г реальна

def _nz(c):
    return F.coalesce(F.col(c), F.lit(0))

_key_cols = list(KEY_NUTRIENTS.values())

QUALITY_RULES = [
    ("has_name",
     "Є назва продукту",
     F.col("name").isNotNull() & (F.trim("name") != "")),
    ("has_key_nutrients",
     "Є цукор, сіль, жир і насичені жири на 100 г",
     F.greatest(*[F.col(c).isNull().cast("int") for c in _key_cols]) == 0),
    ("valid_nutriscore",
     "Nutri-Score a–e",
     F.col("nutriscore_grade").isin(VALID_NUTRISCORE)),
    ("not_obsolete",
     "Продукт не знято з продажу",
     ~F.coalesce(F.col("obsolete"), F.lit(False))),
    ("no_off_nutrition_errors",
     "Немає прапорців помилок OFF щодо таблиці поживності (en:nutrition-*)",
     ~F.exists(F.coalesce(F.col("data_quality_errors_tags"), F.array().cast("array<string>")),
               lambda t: t.startswith("en:nutrition-"))),
    ("nutrients_in_range",
     "Цукор, сіль, жир, насичені жири в межах 0–100 г",
     (F.least(*[F.col(c) for c in _key_cols]) >= 0) & (F.greatest(*[F.col(c) for c in _key_cols]) <= 100)),
    ("satfat_le_fat",
     "Насичені жири ≤ жир",
     F.col("sat_fat_100g") <= F.col("fat_100g") + TOL),
    ("sugars_le_carbs",
     "Цукор ≤ вуглеводи (якщо вуглеводи вказано)",
     F.col("carbs_100g").isNull() | (F.col("sugars_100g") <= F.col("carbs_100g") + TOL)),
    ("macros_sum_le_105",
     "Жир + вуглеводи + білки + сіль ≤ 105 г",
     (_nz("fat_100g") + _nz("carbs_100g") + _nz("proteins_100g") + _nz("salt_100g")) <= 105),
    ("kcal_le_900",
     "Енергія ≤ 900 ккал на 100 г",
     F.col("energy_kcal_100g").isNull() | (F.col("energy_kcal_100g") <= 900)),
    ("salt_plausible",
     "Сіль > 25 г лише в соусах і супах",
     (F.col("salt_100g") <= 25) | F.col("analysis_category").isin(SALT_HIGH_ALLOWED_GROUPS)),
]
RULE = {name: cond for name, _, cond in QUALITY_RULES}

def apply_quality_rules(df):
    for _, _, cond in QUALITY_RULES:
        df = df.filter(F.coalesce(cond, F.lit(False)))
    return df

print(f"config: catalog={CATALOG}, {len(EU_COUNTRIES)} країн, {len(ANALYSIS_GROUPS)} груп, "
      f"{len(QUALITY_RULES)} правил очистки")