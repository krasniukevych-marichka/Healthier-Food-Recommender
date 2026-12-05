# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 02 · EDA сирого дампу Open Food Facts
# MAGIC
# MAGIC **Мета:** зрозуміти структуру і якість даних, щоб
# MAGIC 1. обрати країни й категорії для проєкту (**частина A** — на всьому дампі);
# MAGIC 2. сформулювати правила очистки для silver (**частина B** — у межах обраних країн і категорій).
# MAGIC
# MAGIC **Вхід:** `/Volumes/<catalog>/bronze/raw/full/food.parquet` (ноутбук `01_raw_download`).
# MAGIC **Результат:** списки країн і груп категорій та правила очистки, зафіксовані в `config`;
# MAGIC графіки для звіту в `/Volumes/<catalog>/silver/reports/eda/`.
# MAGIC
# MAGIC

# COMMAND ----------

# MAGIC %run ./config

# COMMAND ----------

import os
import matplotlib.pyplot as plt
import numpy as np

spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.silver.reports")
FIG_DIR = f"/Volumes/{CATALOG}/silver/reports/eda"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 10})

def save(fig, name):
    fig.savefig(f"{FIG_DIR}/{name}.png", dpi=150, bbox_inches="tight")
    plt.show()

def pct(x, n):
    return f"{x:,} ({x / n:.1%})"

EU_CANDIDATES = EU_COUNTRIES + ["en:poland", "en:portugal", "en:austria"]

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC # Частина A. Що брати: країни й категорії
# MAGIC
# MAGIC ## A1. Скільки продуктів придатні для аналізу
# MAGIC **Придатний продукт** — має Nutri-Score a–e, усі чотири ключові нутрієнти на 100 г
# MAGIC (цукор, сіль, жир, насичені жири) і не знятий з продажу. Без цього продукт не можна
# MAGIC ні порівняти, ні рекомендувати.

# COMMAND ----------

raw = spark.read.parquet(RAW_FULL)

usable_cond = F.coalesce(RULE["has_key_nutrients"] & RULE["valid_nutriscore"] & RULE["not_obsolete"],
                         F.lit(False))

allp = (raw.select(
            "code", "countries_tags", "categories_tags", "obsolete", "nutriscore_grade",
            fine_category_col().alias("fine_category"),
            *[nutrient_100g(k).alias(v) for k, v in KEY_NUTRIENTS.items()])
           .withColumn("usable", usable_cond)
       ).cache()

n_all = allp.count()
n_usable = allp.filter("usable").count()
print(f"Всього продуктів у дампі: {n_all:,}")
print(f"Придатних для аналізу:    {pct(n_usable, n_all)}")

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок A1.** Із 4,83 млн продуктів придатні лише **1,33 млн (27,5%)**.
# MAGIC Решта не має таблиці поживності, Nutri-Score або обох. Тобто реально порівнювати можна близько чверті бази.

# COMMAND ----------

# MAGIC %md
# MAGIC ## A2. Країни

# COMMAND ----------

countries = (allp
    .select(F.explode("countries_tags").alias("country"), "usable")
    .groupBy("country")
    .agg(F.count("*").alias("total"), F.sum(F.col("usable").cast("int")).alias("usable"))
    .withColumn("usable_pct", F.round(F.col("usable") / F.col("total") * 100, 1))
    .orderBy(F.desc("usable")))
display(countries.limit(40))

# COMMAND ----------

top = countries.filter(F.col("country") != "en:world").limit(25).toPandas()[::-1]
colors = ["#2b6cb0" if c in EU_COUNTRIES else "#cbd5e0"
          for c in top["country"]]
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(top["country"].str.replace("en:", ""), top["usable"], color=colors)
ax.set_xlabel("Придатних продуктів")
ax.set_title("Топ-25 країн за кількістю придатних продуктів")
ax.text(0.98, 0.02, "темно-синій — обрані країни",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#4a5568")
save(fig, "a2_countries_usable")

# COMMAND ----------

display(allp.withColumn("n_countries", F.size("countries_tags"))
            .groupBy("n_countries").count().orderBy("n_countries").limit(15))

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок A2.**
# MAGIC - Найбільше придатних продуктів у Франції (438 тис.), США (346 тис.), Німеччині (117 тис.), Іспанії (97 тис.), Італії (90 тис.).
# MAGIC   Далі — Велика Британія, Бельгія, Швейцарія, Нідерланди (22–51 тис.), потім Польща, Португалія, Австрія та ін. (7–12 тис.).
# MAGIC - `en:world` — не країна, виключаємо.
# MAGIC - **Франція — третина всіх придатних продуктів.** Тому країни порівнюємо через частки й медіани, а не абсолютні кількості.
# MAGIC - Україна — 2,2 тис. придатних продуктів на всі категорії: замало, це обмеження проєкту.
# MAGIC - 95% продуктів мають одну країну, ~3,5% — дві й більше: розгортання по країнах (`explode`) майже не дублює дані.
# MAGIC   ~23 тис. продуктів без країни — відкидаємо.
# MAGIC
# MAGIC Кандидати для подальшої перевірки: 8 країн з ≥ 22 тис. придатних продуктів + Польща, Португалія, Австрія.

# COMMAND ----------

# MAGIC %md
# MAGIC ## A3. Категорії: чому не можна брати теги як є

# COMMAND ----------

eu_cand = (allp.filter("usable")
               .filter(array_overlap_with("countries_tags", EU_CANDIDATES))).cache()
n_eu = eu_cand.count()
print(f"Придатних продуктів у кандидатних країнах: {n_eu:,}")

display(eu_cand.select(F.explode("categories_tags").alias("cat"))
               .filter(F.col("cat").startswith("en:") & (F.col("cat") != "en:null"))
               .groupBy("cat").count().orderBy(F.desc("count")).limit(40))

# COMMAND ----------

n_fine = eu_cand.filter(F.col("fine_category").isNotNull() & (F.col("fine_category") != "en:null")).count()
fine_counts = eu_cand.groupBy("fine_category").count()
print(f"Заповнено compared_to_category: {pct(n_fine, n_eu)}")
print(f"Унікальних значень: {fine_counts.count():,}")
display(fine_counts.orderBy(F.desc("count")).limit(40))

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок A3.**
# MAGIC - Категорії OFF **ієрархічні**: один продукт має 5–7 тегів (`plant-based-foods` → `snacks` → `sweet-snacks` → `biscuits`).
# MAGIC   Широкі теги змішують непорівнянне (`plant-based-foods`, 249 тис., — і олія, і хліб, і чипси),
# MAGIC   а агрегати за тегами рахують один продукт кілька разів.
# MAGIC - Поле `compared_to_category` (найспецифічніша категорія від OFF) заповнене на 98%, але має 8,4 тис. значень
# MAGIC   нерівної гранулярності: від `groceries` і `beverages` до `panettone` і `smoked-salmons`.
# MAGIC
# MAGIC **Рішення — два рівні категорій:**
# MAGIC | Колонка | Звідки | Для чого |
# MAGIC |---|---|---|
# MAGIC | `analysis_category` | 27 груп середнього рівня, визначені через `categories_tags` | питання 1–2, дашборд, gold-агрегати |
# MAGIC | `fine_category` | `compared_to_category` у нижньому регістрі | рекомендатор: заміна спершу у вузькій категорії |

# COMMAND ----------

# MAGIC %md
# MAGIC ## A4. Групи аналізу
# MAGIC
# MAGIC **Критерій включення категорії:**
# MAGIC 1. упаковані оброблені продукти, склад яких залежить від рецептури виробника (доданий цукор, сіль, жир);
# MAGIC 2. покупець обирає між багатьма брендами на полиці;
# MAGIC 3. достатньо даних у кожній обраній країні;
# MAGIC 4. чіткий тег середнього рівня в таксономії OFF.
# MAGIC
# MAGIC Групи і їхній порядок — у `config.ANALYSIS_GROUPS`. При збігу кількох груп береться перша (специфічні раніше за широкі).
# MAGIC П'ять категорій з пропозиції (йогурти, пластівці, батончики, напої, снеки) входять у список.

# COMMAND ----------

n_match = sum(array_overlap_with("categories_tags", tags).cast("int") for _, tags in ANALYSIS_GROUPS)

eu_g = (eu_cand.withColumn("analysis_category", analysis_category_col())
               .withColumn("n_groups_matched", n_match)).cache()

n_grouped = eu_g.filter(F.col("analysis_category").isNotNull()).count()
print(f"Потрапили в групу: {pct(n_grouped, n_eu)}")

display(eu_g.groupBy("n_groups_matched").count().orderBy("n_groups_matched"))

# COMMAND ----------

display(eu_g.filter("n_groups_matched > 1")
            .select("analysis_category",
                    F.filter("categories_tags", lambda t: t.isin(ALL_CATEGORY_TAGS)).alias("matched_tags"))
            .groupBy("analysis_category", "matched_tags").count()
            .orderBy(F.desc("count")).limit(25))

# COMMAND ----------

# MAGIC %md
# MAGIC **Перетини.** ~7% продуктів підходять під кілька груп. Порядок розводить їх логічно:
# MAGIC йогурти — не десерти, суп/піца/салат — не «готові страви», шоколадні цукерки — шоколад,
# MAGIC м'ясні й сирні пасти — м'ясо й сири, нектари — соки. Спірний випадок — свіжі сири (fromage blanc)
# MAGIC потрапляють у `dairy_desserts`; за складом вони ближчі до йогуртів, ніж до твердих сирів, тому це прийнятно.

# COMMAND ----------

# MAGIC %md
# MAGIC ## A5. Матриця країна × група: остаточний вибір країн

# COMMAND ----------

matrix = (eu_g.filter(F.col("analysis_category").isNotNull())
              .select(F.explode("countries_tags").alias("country"), "analysis_category")
              .filter(F.col("country").isin(EU_CANDIDATES))
              .groupBy("analysis_category").pivot("country", EU_CANDIDATES).count()
              .na.fill(0).orderBy("analysis_category"))
display(matrix)

# COMMAND ----------

m = matrix.toPandas().set_index("analysis_category")[EU_CANDIDATES]
fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(np.log10(m.values.clip(min=1)), cmap="Blues", aspect="auto")
ax.set_xticks(range(len(m.columns)), [c.replace("en:", "") for c in m.columns], rotation=45, ha="right")
ax.set_yticks(range(len(m.index)), m.index)
for i in range(m.shape[0]):
    for j in range(m.shape[1]):
        v = m.values[i, j]
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=7,
                color="#c53030" if v < MIN_PRODUCTS_PER_CELL else ("white" if v > 3000 else "black"),
                fontweight="bold" if v < MIN_PRODUCTS_PER_CELL else "normal")
ax.axvline(len(EU_COUNTRIES) - 0.5, color="#c53030", lw=1.5, ls="--")
ax.set_title(f"Придатні продукти: група × країна (червоним — < {MIN_PRODUCTS_PER_CELL})")
save(fig, "a5_country_group_matrix")

print("Мінімальна клітинка по країні:")
print(m.min().sort_values().to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок A5 — обираємо 8 країн:** Франція, Німеччина, Іспанія, Італія, Велика Британія, Бельгія, Швейцарія, Нідерланди.
# MAGIC У них кожна з 27 груп має ≥ 150 придатних продуктів. У Польщі, Португалії й Австрії в кількох групах < 100
# MAGIC (крекери, тістечка, піца, салати, супи) — статистичні тести й пошук замінників там були б ненадійні.

# COMMAND ----------

# MAGIC %md
# MAGIC ## A6. Що лишилось поза групами

# COMMAND ----------

rest = eu_g.filter(F.col("analysis_category").isNull())
print(f"Поза групами: {pct(rest.count(), n_eu)}")
display(rest.groupBy("fine_category").count().orderBy(F.desc("count")).limit(40))

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок A6.** Поза групами (~38%) переважно **необроблені або одноінгредієнтні** продукти:
# MAGIC оливкова й соняшникова олія, куряча грудка, лосось, молоко, горіхи, рис, вершкове масло, кава, чай, мед.
# MAGIC У них немає рецептури, яку виробник міг би зробити здоровішою, — за критерієм 1 вони свідомо поза фокусом.
# MAGIC Решта — дрібні або надто широкі значення (`groceries`, `plant-based-foods`), які не дають порівнянної групи.

# COMMAND ----------

allp.unpersist(); eu_cand.unpersist(); eu_g.unpersist()

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC # Частина B. Якість даних у межах проєкту
# MAGIC
# MAGIC Беремо **всі** продукти в 8 країнах і 27 групах (не лише придатні), щоб побачити, скільки даних
# MAGIC губить кожне правило очистки.

# COMMAND ----------

scope = (flatten_products(filter_scope(raw))
            .filter(F.col("analysis_category").isNotNull())).cache()
n_scope = scope.count()
print(f"Продуктів у межах проєкту (8 країн, 27 груп): {n_scope:,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## B1. Пропуски

# COMMAND ----------

miss_cols = ["name", "ingredients", "nutriscore_grade",
             "sugars_100g", "salt_100g", "fat_100g", "sat_fat_100g",
             "energy_kcal_100g", "carbs_100g", "proteins_100g", "fiber_100g"]

def missing_expr(c):
    m_ = F.col(c).isNull()
    if c == "nutriscore_grade":
        m_ = m_ | ~F.col(c).isin(VALID_NUTRISCORE)
    if c in ("name", "ingredients"):
        m_ = m_ | (F.trim(F.col(c)) == "")
    return F.round(F.avg(m_.cast("int")) * 100, 1).alias(c)

display(scope.select([missing_expr(c) for c in miss_cols]))

miss_by_grp = (scope.groupBy("analysis_category")
                    .agg(F.count("*").alias("n"), *[missing_expr(c) for c in miss_cols])
                    .orderBy("analysis_category"))
display(miss_by_grp)

# COMMAND ----------

mg = miss_by_grp.toPandas().set_index("analysis_category")[miss_cols]
fig, ax = plt.subplots(figsize=(10, 9))
ax.imshow(mg.values, cmap="Reds", vmin=0, vmax=80, aspect="auto")
ax.set_xticks(range(len(miss_cols)), [c.replace("_100g", "") for c in miss_cols], rotation=45, ha="right")
ax.set_yticks(range(len(mg.index)), mg.index)
for i in range(mg.shape[0]):
    for j in range(mg.shape[1]):
        ax.text(j, i, f"{mg.values[i, j]:.0f}", ha="center", va="center", fontsize=7,
                color="white" if mg.values[i, j] > 50 else "black")
ax.set_title("Частка пропусків, % (група × поле)")
save(fig, "b1_missing_by_group")

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок B1.**
# MAGIC - Назва відсутня в ~1,6% — обов'язкове поле.
# MAGIC - Ключові нутрієнти відсутні в ~10–11%, сіль — у ~14%. Пропуски йдуть **разом**: це продукти зовсім без таблиці поживності.
# MAGIC - Клітковина відсутня в 54% — необов'язкова (Nutri-Score її вже врахував).
# MAGIC - Текст інгредієнтів відсутній у ~49% — див. B5.
# MAGIC - Аномалія в `sweet_spreads` (34–43% пропусків) пояснюється медом — див. B3.

# COMMAND ----------

# MAGIC %md
# MAGIC ## B2. Nutri-Score і сіль

# COMMAND ----------

has_nutr = F.coalesce(RULE["has_key_nutrients"], F.lit(False))
n_has_nutr = scope.filter(has_nutr).count()

ns = scope.filter(has_nutr).groupBy("nutriscore_grade").count().orderBy("nutriscore_grade")
display(ns)

display(scope.filter(has_nutr & ~F.col("nutriscore_grade").isin(VALID_NUTRISCORE))
             .groupBy("analysis_category", "nutriscore_grade").count()
             .orderBy(F.desc("count")).limit(20))

# COMMAND ----------

nsp = ns.filter(F.col("nutriscore_grade").isin(VALID_NUTRISCORE)).toPandas()
ns_colors = {"a": "#038141", "b": "#85bb2f", "c": "#fecb02", "d": "#ee8100", "e": "#e63e11"}
fig, ax = plt.subplots(figsize=(6, 3.5))
share = nsp["count"] / nsp["count"].sum() * 100
ax.bar(nsp["nutriscore_grade"].str.upper(), share, color=[ns_colors[g] for g in nsp["nutriscore_grade"]])
for x, s in zip(nsp["nutriscore_grade"].str.upper(), share):
    ax.text(x, s + 0.8, f"{s:.0f}%", ha="center")
ax.set_ylabel("% продуктів")
ax.set_title("Розподіл Nutri-Score (продукти з повними нутрієнтами)")
save(fig, "b2_nutriscore_distribution")

# COMMAND ----------

display(scope.agg(
    F.sum(F.col("salt_100g").isNull().cast("int")).alias("salt_null"),
    F.sum((F.col("salt_100g").isNull() & F.col("sodium_100g").isNotNull()).cast("int")).alias("salt_null_sodium_ok"),
))
display(scope.filter(F.col("salt_100g").isNotNull() & (F.col("sodium_100g") > 0))
             .select((F.col("salt_100g") / F.col("sodium_100g")).alias("salt_to_sodium"))
             .summary("1%", "25%", "50%", "75%", "99%"))

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок B2.**
# MAGIC - Якщо нутрієнти є, Nutri-Score відсутній лише в **~2,4%** (`unknown` — переважно паста й супи, де потрібні значення
# MAGIC   в готовому вигляді; `not-applicable` — спортивні батончики й добавки). Тому Nutri-Score a–e робимо **обов'язковим**.
# MAGIC - **62% продуктів мають D або E, лише 13% — A або B.** Очікувано для оброблених продуктів і саме тому питання
# MAGIC   про здоровіші альтернативи має сенс.
# MAGIC - Сіль = натрій × 2,5 (медіана рівно 2,5) — OFF рахує одне з іншого. Там, де солі немає, немає й натрію,
# MAGIC   тож відновлювати нічого.

# COMMAND ----------

# MAGIC %md
# MAGIC ## B3. Мед — чому виключено

# COMMAND ----------

spreads = (flatten_products(filter_scope(raw))
              .filter(array_overlap_with("categories_tags", ["en:sweet-spreads"]))
              .withColumn("is_honey", array_overlap_with("categories_tags", EXCLUDE_TAGS)))
display(spreads.groupBy("is_honey")
               .agg(F.count("*").alias("n"),
                    F.round(F.avg(F.col("sugars_100g").isNull().cast("int")) * 100, 1).alias("sugars_missing_pct"))
               .orderBy("is_honey"))

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок B3.** У меду цукор відсутній у 65–80% продуктів, в інших солодких намазках — у 6–15%.
# MAGIC В ЄС необроблені одноінгредієнтні продукти (як мед) звільнені від обов'язкової таблиці поживності
# MAGIC (Регламент 1169/2011, додаток V), і рецептури, яку можна покращити, у них немає. Виключено через `EXCLUDE_TAGS`.

# COMMAND ----------

# MAGIC %md
# MAGIC ## B4. Неможливі значення і прапорці OFF
# MAGIC
# MAGIC Перевіряємо на **базі** — продуктах, що мають назву, ключові нутрієнти, Nutri-Score і не зняті з продажу.

# COMMAND ----------

base_rules = ["has_name", "has_key_nutrients", "valid_nutriscore", "not_obsolete"]
base = dedup_latest(scope)
for r_ in base_rules:
    base = base.filter(F.coalesce(RULE[r_], F.lit(False)))
base = base.cache()
n_base = base.count()
print(f"База: {n_base:,}")

check_rules = [r_ for r_, _, _ in QUALITY_RULES if r_ not in base_rules]
display(base.agg(*[F.sum((~F.coalesce(RULE[r_], F.lit(False))).cast("int")).alias(r_)
                   for r_ in check_rules]))

# COMMAND ----------

display(base.select(F.explode("data_quality_errors_tags").alias("err"))
            .groupBy("err").count().orderBy(F.desc("count")).limit(25))

# COMMAND ----------

display(base.filter(F.col("salt_100g") > 25)
            .groupBy("analysis_category", "fine_category").count()
            .orderBy(F.desc("count")).limit(20))
display(base.filter(F.col("salt_100g") > 25)
            .select("name", "analysis_category", "fine_category", "salt_100g")
            .orderBy(F.desc("salt_100g")).limit(15))

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок B4.**
# MAGIC - Явних фізичних помилок мало (десятки–сотні продуктів): нутрієнт > 100 г, насичені жири > жиру, цукор > вуглеводів,
# MAGIC   сума макронутрієнтів > 105 г, > 900 ккал.
# MAGIC - Більшість проблем ловить **власна валідація OFF** (`data_quality_errors_tags`, ~14,5 тис.).
# MAGIC   Прапорці двох типів:
# MAGIC   - `en:nutrition-*` — суперечлива таблиця поживності (ккал не сходяться з макронутрієнтами чи кДж, сіль ≠ натрій × 2,5,
# MAGIC     сума > 105 г, порція без розміру) → **відкидаємо**, бо це саме ті значення, з якими працюємо;
# MAGIC   - категорії, етикетки, порції (`mutually-exclusive-tags…`, `vegan-label-but-non-vegan…`) → **ігноруємо**.
# MAGIC - Сіль > 25 г: справжня в соєвому соусі, нуок-мамі, бульйонах (`sauces`, `soups`), але в печиві, кетчупі, джерках
# MAGIC   значення 400–5 000 г — міліграми, введені як грами. Правило: сіль > 25 г дозволена лише в `sauces` і `soups`.
# MAGIC - Частка проблемних продуктів по групах рівномірна (1,4–4,8%): очистка не перекошує порівняння між групами.

# COMMAND ----------

# MAGIC %md
# MAGIC ## B5. Дублікати й штрихкоди

# COMMAND ----------

dups = scope.groupBy("code").count().filter("count > 1")
n_dup_codes = dups.count()
print(f"Кодів, що повторюються: {n_dup_codes:,}  (зайвих рядків: {dups.agg(F.sum(F.col('count') - 1)).first()[0] or 0:,})")
display(dups.orderBy(F.desc("count")).limit(10))

display(scope.withColumn("code_len", F.length("code"))
             .groupBy("code_len").count().orderBy("code_len"))

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок B5.**
# MAGIC - Є коди, що трапляються двічі → **дедуплікація за `code`**, лишаємо запис з найновішим `last_modified_t`.
# MAGIC   Виконується першою, до всіх фільтрів.
# MAGIC - 93% кодів — EAN-13, ~6% — EAN-8. ~4,7 тис. мають довжину 14–32 (внутрішні коди магазинів, формати GS1) —
# MAGIC   це валідні продукти, лишаємо.

# COMMAND ----------

# MAGIC %md
# MAGIC ## B6. Воронка очистки
# MAGIC Правила з `config.QUALITY_RULES`, застосовані послідовно.

# COMMAND ----------

steps = [("у межах проєкту", n_scope)]
df = dedup_latest(scope)
steps.append(("дедуплікація за code", df.count()))
for name, desc, cond in QUALITY_RULES:
    df = df.filter(F.coalesce(cond, F.lit(False)))
    steps.append((desc, df.count()))
clean = df.cache()
n_clean = steps[-1][1]

funnel = spark.createDataFrame(
    [(i, s, n, steps[i - 1][1] - n if i else 0) for i, (s, n) in enumerate(steps)],
    "step INT, rule STRING, remaining LONG, dropped LONG")
display(funnel)
print(f"Після очистки: {pct(n_clean, n_scope)} від продуктів у межах проєкту")

# COMMAND ----------

fp = funnel.toPandas()
fig, ax = plt.subplots(figsize=(9, 6))
y = range(len(fp))[::-1]
ax.barh(list(y), fp["remaining"], color="#2b6cb0")
for yi, (rem, drop) in zip(y, zip(fp["remaining"], fp["dropped"])):
    ax.text(rem, yi, f"  {rem:,}" + (f"  (−{drop:,})" if drop else ""), va="center", fontsize=8)
ax.set_yticks(list(y), fp["rule"], fontsize=8)
ax.set_xlabel("Продуктів")
ax.set_title("Воронка очистки: від продуктів у межах проєкту до silver")
ax.set_xlim(0, fp["remaining"].max() * 1.3)
save(fig, "b6_cleaning_funnel")

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок B6.** Найбільше продуктів відкидає відсутність нутрієнтів (11%) — це продукти без таблиці поживності.
# MAGIC Правила якості відкидають ще 2,6%. Загальний шлях:
# MAGIC 4,83 млн у дампі → 606 тис. у межах проєкту → **~484 тис. після очистки**
# MAGIC (точні числа — у таблиці воронки).

# COMMAND ----------

# MAGIC %md
# MAGIC ## B7. Одиниці: чи коректно OFF перераховує «на порцію» в «на 100 г»

# COMMAND ----------

display(clean.groupBy("nutrition_data_per").count().orderBy(F.desc("count")))
display(clean.groupBy("analysis_category")
             .pivot("nutrition_data_per", ["100g", "serving"])
             .agg(F.round(F.percentile_approx("energy_kcal_100g", 0.5), 0))
             .orderBy("analysis_category"))

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок B7.** Медіанна енергія на 100 г для продуктів, внесених «на порцію», майже збігається з внесеними
# MAGIC «на 100 г» (батончики 445 / 443, печиво 480 / 483 ккал). OFF перераховує коректно, окреме правило не потрібне.
# MAGIC Поле `nutrition_data_per` порожнє у ~91% продуктів, тож спиратися на нього й не можна.

# COMMAND ----------

# MAGIC %md
# MAGIC ## B8. Інгредієнти (вхід для рекомендатора)

# COMMAND ----------

has_ingr = (F.col("ingredients").isNotNull() & (F.trim("ingredients") != "")).cast("int")
print(f"Є текст інгредієнтів: {clean.agg(F.avg(has_ingr)).first()[0]:.1%}")
ingr = (clean.groupBy("analysis_category")
             .agg(F.count("*").alias("n"), F.round(F.avg(has_ingr) * 100, 1).alias("has_ingredients_pct"))
             .orderBy("has_ingredients_pct"))
display(ingr)

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок B8.** Текст інгредієнтів є лише в 40–76% продуктів залежно від групи (найменше — випічка, сири, м'ясо).
# MAGIC Структуровані `ingredients_tags` цього не компенсують: без тексту немає й тегів.
# MAGIC **Для рекомендатора:** основа ембедінгу — назва + категорія; інгредієнти додаються, коли є.

# COMMAND ----------

# MAGIC %md
# MAGIC ## B9. Підсумкове покриття: країна × група після очистки

# COMMAND ----------

final_matrix = (clean.select(F.explode("countries_tags").alias("country"), "analysis_category")
                     .filter(F.col("country").isin(EU_COUNTRIES))
                     .groupBy("analysis_category").pivot("country", EU_COUNTRIES).count()
                     .na.fill(0).orderBy("analysis_category"))
display(final_matrix)

fm = final_matrix.toPandas().set_index("analysis_category")[EU_COUNTRIES]
print(f"Пар продукт × країна: {int(fm.values.sum()):,}")
print(f"Мінімальна клітинка: {int(fm.values.min()):,}  "
      f"({fm.stack().idxmin()[0]} × {fm.stack().idxmin()[1].replace('en:', '')})")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC # Підсумок EDA
# MAGIC
# MAGIC ### Вибір обсягу
# MAGIC | Рішення | Обґрунтування |
# MAGIC |---|---|
# MAGIC | **8 країн:** FR, DE, ES, IT, UK, BE, CH, NL | у кожній ≥ 150 придатних продуктів у кожній групі (A5) |
# MAGIC | **27 груп** середнього рівня (`analysis_category`) | теги OFF ієрархічні й нерівної гранулярності (A3); критерій — оброблені продукти з рецептурою (A4, A6) |
# MAGIC | **`fine_category`** = `compared_to_category` | вузька категорія для рекомендатора (A3) |
# MAGIC | Мед виключено | 65–80% без нутрієнтів, без рецептури (B3) |
# MAGIC
# MAGIC ### Правила очистки (silver) — `config.QUALITY_RULES`
# MAGIC 0. Дедуплікація за `code` (найновіший `last_modified_t`).
# MAGIC 1. Є назва.
# MAGIC 2. Є цукор, сіль, жир, насичені жири на 100 г.
# MAGIC 3. Nutri-Score a–e.
# MAGIC 4. Не знято з продажу.
# MAGIC 5. Немає прапорців помилок OFF `en:nutrition-*`.
# MAGIC 6. Ключові нутрієнти в межах 0–100 г.
# MAGIC 7. Насичені жири ≤ жир; цукор ≤ вуглеводи (допуск 0,5 г).
# MAGIC 8. Жир + вуглеводи + білки + сіль ≤ 105 г; енергія ≤ 900 ккал.
# MAGIC 9. Сіль > 25 г лише в `sauces` і `soups`.
# MAGIC 10. Розгортання по країнах: рядок = продукт × країна з 8 обраних.