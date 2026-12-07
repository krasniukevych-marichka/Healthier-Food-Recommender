# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 06 · Аналіз
# MAGIC
# MAGIC Відповіді на два ключові питання проєкту на gold-таблицях (`05_gold`):
# MAGIC 1. **Скільки є простору для покращення?** Наскільки різняться продукти всередині однієї групи
# MAGIC    і як часто для продукту є здоровіша альтернатива.
# MAGIC 2. **Чи важлива країна?** Чи відрізняються ті самі групи між 8 європейськими країнами.
# MAGIC
# MAGIC Третє питання, чи може модель знайти заміну, — у ноутбуці рекомендатора.
# MAGIC
# MAGIC Графіки зберігаються в `/Volumes/<catalog>/gold/reports/analysis/` для звіту й презентації.
# MAGIC Результати тестів — у таблиці `gold.analysis_country_tests`.

# COMMAND ----------

# MAGIC %run ./config

# COMMAND ----------

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

GOLD = f"{CATALOG}.gold"
pf = spark.table(f"{GOLD}.product_features")
cs = spark.table(f"{GOLD}.category_country_stats").toPandas()
ct = spark.table(f"{GOLD}.category_stats").toPandas()

spark.sql(f"CREATE VOLUME IF NOT EXISTS {GOLD}.reports")
FIG_DIR = f"/Volumes/{CATALOG}/gold/reports/analysis"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 10})
NS_COLORS = {"a": "#038141", "b": "#85bb2f", "c": "#fecb02", "d": "#ee8100", "e": "#e63e11"}
COUNTRIES = ["France", "Germany", "Spain", "Italy", "United Kingdom", "Belgium", "Switzerland", "Netherlands"]

def save(fig, name):
    fig.savefig(f"{FIG_DIR}/{name}.png", dpi=150, bbox_inches="tight")
    plt.show()

cols = ["code", "country", "analysis_category", "nutriscore_grade", "nutriscore_rank",
        "sugars_100g", "salt_100g", "sat_fat_100g", "has_ab_alt_in_fine", "has_better_in_fine"]
pc = pf.select(cols).toPandas()
pu = pc.drop_duplicates("code")
print(f"Продукт × країна: {len(pc):,}   Унікальних продуктів: {len(pu):,}")

# COMMAND ----------

# MAGIC %md
# MAGIC # Питання 1. Скільки є простору для покращення?
# MAGIC
# MAGIC ## 1.1 Розкид нутрієнтів усередині груп

# COMMAND ----------

order = ct.sort_values("sugars_p50")["analysis_category"].tolist()

fig, axes = plt.subplots(1, 3, figsize=(15, 9), sharey=True)
for ax, (col, title) in zip(axes, [("sugars_100g", "Цукор, г/100 г"),
                                   ("salt_100g", "Сіль, г/100 г"),
                                   ("sat_fat_100g", "Насичені жири, г/100 г")]):
    data = [pu.loc[pu["analysis_category"] == c, col].values for c in order]
    ax.boxplot(data, vert=False, showfliers=False, widths=0.6,
               medianprops={"color": "#c53030"}, boxprops={"color": "#2b6cb0"})
    ax.set_title(title)
    ax.set_yticks(range(1, len(order) + 1), order)
fig.suptitle("Розподіл ключових нутрієнтів у групах (без викидів)", fontweight="bold")
fig.tight_layout()
save(fig, "q1_nutrient_boxplots")

# COMMAND ----------

spread = ct[["analysis_category", "n_products",
             "sugars_p10", "sugars_p50", "sugars_p90", "sugars_iqr",
             "salt_p10", "salt_p50", "salt_p90",
             "sat_fat_p10", "sat_fat_p50", "sat_fat_p90"]].copy()
# у скільки разів «верхні» 10% продуктів відрізняються від «нижніх» 10%
for n in ["sugars", "salt", "sat_fat"]:
    spread[f"{n}_p90_minus_p10"] = (spread[f"{n}_p90"] - spread[f"{n}_p10"]).round(2)
display(spread.sort_values("sugars_p90_minus_p10", ascending=False))

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок 1.1.** Найбільший розкид цукру я побачила в солодких групах, де між десятою і дев'яностою процентилями кондитерки лежить від 24 до 73 г на 100 г, у батончиках від 10 до 52 г, а в шоколаді від 19 до 56 г. Окремо виділились пластівці, у яких цукор коливається від 1 до 27 г, тобто покупець в одній групі може взяти продукт майже без цукру або з чвертю ваги цукру. За сіллю найбільше різняться соуси, ковбаси й м'ясні вироби та крекери, а за насиченими жирами сири, кондитерка й рослинне молоко, де кокосові напої дають до 14,5 г проти 0,1 г у звичайних. Найменше відрізняються між собою супи, піца, паста, хліб і соки, тож у цих групах вибір конкретного продукту мало змінює вміст цукру.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.2 Nutri-Score по групах

# COMMAND ----------

ns = ct.set_index("analysis_category")[[f"share_{g}" for g in "abcde"]].loc[order]
fig, ax = plt.subplots(figsize=(9, 9))
left = np.zeros(len(ns))
for g in "abcde":
    ax.barh(ns.index, ns[f"share_{g}"] * 100, left=left, color=NS_COLORS[g], label=g.upper())
    left += ns[f"share_{g}"].values * 100
ax.set_xlabel("% продуктів")
ax.set_xlim(0, 100)
ax.legend(title="Nutri-Score", ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
ax.set_title("Розподіл Nutri-Score у групах", pad=30)
save(fig, "q1_nutriscore_by_group")

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок 1.2.** Солодкі групи виявились майже повністю D або E, і в шоколаді, печиві, тістечках і випічці продукти з A чи B майже не трапляються, тому для них здоровіша альтернатива здебільшого означає менш шкідливий варіант. Найширший розкид від A до E я побачила в пластівцях, молочних десертах, йогуртах, хлібі, готових стравах, рослинних аналогах м'яса й супах, і саме в цих групах вибір продукту найбільше змінює Nutri-Score. Паста є винятком, бо в ній більшість продуктів має A, а сири й ковбасні вироби навпаки майже не мають A чи B, оскільки їхній склад визначає сама природа продукту, а не рецептура.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.3 Як часто є здоровіша альтернатива
# MAGIC Для продуктів з Nutri-Score D або E: чи є в тій самій країні і вузькій категорії продукт з A або B.

# COMMAND ----------

de = pc[pc["nutriscore_rank"] >= 4]
alt = (de.groupby("analysis_category")["has_ab_alt_in_fine"].mean().mul(100)
         .sort_values())
overall = de["has_ab_alt_in_fine"].mean()
print(f"Продуктів D/E (продукт × країна): {len(de):,}")
print(f"З них мають альтернативу A/B у тій самій вузькій категорії й країні: {overall:.1%}")

fig, ax = plt.subplots(figsize=(8, 8))
ax.barh(alt.index, alt.values, color=["#38a169" if v >= 50 else "#dd6b20" for v in alt.values])
ax.axvline(overall * 100, color="#4a5568", ls="--", lw=1)
ax.text(overall * 100, -0.9, f" усього {overall:.0%}", color="#4a5568", fontsize=8)
for y, v in enumerate(alt.values):
    ax.text(v + 1, y, f"{v:.0f}%", va="center", fontsize=8)
ax.set_xlim(0, 105)
ax.set_xlabel("% продуктів D/E, для яких є замінник A/B")
ax.set_title("Чи є здоровіша заміна для продуктів D/E")
save(fig, "q1_alternative_availability")

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок 1.3.** Із 351 227 продуктів з Nutri-Score D або E у 65,7% випадків у тій самій країні і тій самій вузькій категорії знайшовся продукт з A або B, тобто для двох третин «поганих» продуктів на полиці вже існує здоровіша заміна. Найчастіше заміна є в газованих напоях, рослинних аналогах м'яса, хлібі, супах і пластівцях, де частка сягає 90–94%, хоча в напоях заміною часто стає напій з підсолоджувачем, який Nutri-Score оцінює краще. Найрідше заміна трапляється в шоколаді та випічці, де вона є лише для 34–35% продуктів, і для цих груп рекомендатор має шукати продукт хоча б на клас кращий, а не одразу A чи B.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.4 Статистика: розкид усередині груп більший, ніж між ними?
# MAGIC Якщо більша частина різниці в цукрі припадає на продукти в межах однієї групи, а не на різницю між групами,
# MAGIC то вибір конкретного продукту важить не менше, ніж вибір типу продукту. Міряємо через η²
# MAGIC (частка дисперсії, яку пояснює група).

# COMMAND ----------

def eta_squared(df, value, group):
    grand = df[value].mean()
    g = df.groupby(group)[value]
    ss_between = (g.count() * (g.mean() - grand) ** 2).sum()
    ss_total = ((df[value] - grand) ** 2).sum()
    return ss_between / ss_total

eta = pd.DataFrame([
    {"нутрієнт": n, "η² (між групами)": round(eta_squared(pu, c, "analysis_category"), 3)}
    for n, c in [("цукор", "sugars_100g"), ("сіль", "salt_100g"), ("насичені жири", "sat_fat_100g")]
])
eta["частка всередині груп"] = (1 - eta["η² (між групами)"]).round(3)
display(eta)

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок 1.4.** Для цукру група пояснила 75% розкиду, тож тут насамперед важить, який тип продукту людина купує, а не який бренд усередині типу. Для солі вийшло навпаки, бо група пояснила лише 29%, а 71% розкиду лишився всередині груп, отже сіль найбільше залежить від вибору конкретного хліба, сиру чи ковбаси. Насичені жири опинились посередині з часткою 60% між групами, і саме для солі та жирів рекомендатор у межах категорії дає найбільшу користь.

# COMMAND ----------

# MAGIC %md
# MAGIC # Питання 2. Чи важлива країна?
# MAGIC
# MAGIC Франція дає третину всіх продуктів, тому порівнюємо частки й медіани, а не кількості.
# MAGIC Продукт, що продається в кількох країнах, враховується в кожній із них.
# MAGIC
# MAGIC ## 2.1 Медіана цукру по групах і країнах
# MAGIC Значення — відношення медіани в країні до медіани групи по всіх 8 країнах (1,0 = як у середньому).

# COMMAND ----------

def heatmap(pivot, title, name, fmt="{:.2f}", cmap="RdYlGn_r", center=None, vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(pivot.values, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(pivot.shape[1]), pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(pivot.shape[0]), pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.6)
    ax.set_title(title)
    save(fig, name)

sug = cs.pivot(index="analysis_category", columns="country", values="sugars_p50")[COUNTRIES].loc[order]
sug_rel = sug.div(ct.set_index("analysis_category")["sugars_p50"].loc[order].replace(0, np.nan), axis=0)
heatmap(sug_rel, "Медіана цукру відносно середньої по групі", "q2_sugar_relative",
        vmin=0.5, vmax=1.5)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2.2 Частка здорових продуктів (A/B) по групах і країнах

# COMMAND ----------

ab = cs.pivot(index="analysis_category", columns="country", values="share_ab")[COUNTRIES].loc[order] * 100
heatmap(ab, "Частка продуктів з Nutri-Score A або B, %", "q2_share_ab",
        fmt="{:.0f}", cmap="RdYlGn", vmin=0, vmax=100)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2.3 Загальне порівняння країн
# MAGIC Щоб склад кошика (у Франції більше йогуртів, у Британії більше снеків тощо) не спотворював порівняння,
# MAGIC беремо середнє по групах з однаковою вагою.

# COMMAND ----------

country_summary = (cs.groupby("country")
                     .agg(share_ab=("share_ab", "mean"),
                          share_de=("share_de", "mean"),
                          share_de_with_ab_alt=("share_de_with_ab_alt", "mean"),
                          n_products=("n_products", "sum"))
                     .reindex(COUNTRIES).sort_values("share_ab"))
display(country_summary.round(3).reset_index())

fig, ax = plt.subplots(figsize=(8, 4.5))
y = range(len(country_summary))
ax.barh(y, country_summary["share_ab"] * 100, color="#38a169", label="A/B")
ax.barh(y, country_summary["share_de"] * 100, left=100 - country_summary["share_de"] * 100,
        color="#e53e3e", label="D/E")
ax.set_yticks(list(y), country_summary.index)
ax.set_xlim(0, 100)
ax.set_xlabel("% продуктів (середнє по групах)")
ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
ax.set_title("Частка A/B і D/E по країнах", pad=25)
save(fig, "q2_country_summary")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2.4 Статистичні тести
# MAGIC Для кожної групи окремо:
# MAGIC - **χ²** — чи залежить розподіл Nutri-Score від країни; сила зв'язку — **V Крамера**;
# MAGIC - **Краскел–Волліс** — чи відрізняється цукор між країнами; сила — **ε²**.
# MAGIC
# MAGIC Вибірки великі (тисячі продуктів), тож майже все вийде «значущим». Тому дивимось насамперед на силу ефекту:
# MAGIC V < 0,1 і ε² < 0,01 — різниця практично несуттєва. p-значення скориговані на множинні порівняння (Бенджаміні–Хохберг).

# COMMAND ----------

def bh_adjust(p):
    p = np.asarray(p, dtype=float)
    n = len(p)
    idx = np.argsort(p)
    adj = np.empty(n)
    adj[idx] = np.minimum.accumulate((p[idx] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(adj, 1)

rows = []
for cat in order:
    d = pc[pc["analysis_category"] == cat]
    table = pd.crosstab(d["country"], d["nutriscore_grade"])
    chi2, p_chi, dof, _ = stats.chi2_contingency(table)
    n = table.values.sum()
    cramers_v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))

    groups = [g["sugars_100g"].values for _, g in d.groupby("country")]
    h, p_kw = stats.kruskal(*groups)
    eps2 = (h - len(groups) + 1) / (n - len(groups))

    rows.append({"analysis_category": cat, "n": int(n),
                 "chi2_p": p_chi, "cramers_v": round(cramers_v, 3),
                 "kruskal_sugar_p": p_kw, "epsilon2_sugar": round(eps2, 4)})

tests = pd.DataFrame(rows)
tests["chi2_p_adj"] = bh_adjust(tests["chi2_p"])
tests["kruskal_sugar_p_adj"] = bh_adjust(tests["kruskal_sugar_p"])
tests["effect"] = np.select(
    [(tests["cramers_v"] >= 0.3) | (tests["epsilon2_sugar"] >= 0.14),
     (tests["cramers_v"] >= 0.1) | (tests["epsilon2_sugar"] >= 0.01)],
    ["сильний", "помітний"], default="слабкий")

spark.createDataFrame(tests).write.mode("overwrite").option("overwriteSchema", "true") \
     .saveAsTable(f"{GOLD}.analysis_country_tests")
display(tests.sort_values("cramers_v", ascending=False))

# COMMAND ----------

t = tests.sort_values("cramers_v")
fig, ax = plt.subplots(figsize=(8, 8))
ax.barh(t["analysis_category"], t["cramers_v"],
        color=t["effect"].map({"сильний": "#c53030", "помітний": "#dd6b20", "слабкий": "#a0aec0"}))
ax.axvline(0.1, color="#4a5568", ls="--", lw=1)
ax.set_xlabel("V Крамера (Nutri-Score × країна)")
ax.set_title("Наскільки країна впливає на Nutri-Score у групі")
save(fig, "q2_cramers_v")

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок 2.** Через великі вибірки всі тести вийшли статистично значущими, проте сила ефекту в більшості груп була малою, з V Крамера від 0,05 до 0,14, і лише в готових салатах країна мала сильний вплив, з V 0,17 та ε² для цукру 0,15. Якщо брати середнє по групах, найбільшу частку продуктів A або B мали Велика Британія з 22,8% і Нідерланди з 21,7%, а найменшу Німеччина й Швейцарія з близько 14,6%, при цьому частка D або E скрізь трималась між 51% і 60%. Британія вирізнилась передусім солоними готовими продуктами, як-от супами з 70% A або B і готовими стравами з 46%, а Нідерланди йогуртами й пластівцями з помітно меншим цукром. Найчастіше заміну для продукту D або E можна знайти у Франції, де це вдалось для 78% продуктів, тоді як у Нідерландах лише для 55,5%, і це радше наслідок того, що у Франції значно більший асортимент у базі, ніж того, що французькі продукти здоровіші. На тепловій карті цукру я не брала до уваги сири, солоні намазки й чипси, бо медіана цукру в них менша за 2 г і навіть мала різниця дає велике відношення.

# COMMAND ----------

# MAGIC %md
# MAGIC # Глибше: три додаткові питання
# MAGIC
# MAGIC Після основного аналізу ми виріщили перевірити окремо:
# MAGIC 1. чи залежить наявність заміни від розміру асортименту, бо у Франції заміну знаходили найчастіше;
# MAGIC 2. наскільки сильно покращує склад перехід на продукт A або B у тій самій вузькій категорії;
# MAGIC 3. чи збігається Nutri-Score зі ступенем обробки за шкалою NOVA.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3.1 Асортимент і наявність заміни

# COMMAND ----------

d = pf.filter("nutriscore_rank >= 4") \
    .select("country", "analysis_category", "n_in_fine", "has_ab_alt_in_fine").toPandas()

bins = [0, 10, 30, 100, 300, 1000, np.inf]
labels = ["<10", "10–29", "30–99", "100–299", "300–999", "1000+"]
d["size_bin"] = pd.cut(d["n_in_fine"], bins=bins, labels=labels, right=False)
by_size = d.groupby("size_bin", observed=True)["has_ab_alt_in_fine"].agg(share="mean", n="size")
display(by_size.reset_index())

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(by_size.index.astype(str), by_size["share"] * 100, color="#2b6cb0")
for x, v in enumerate(by_size["share"] * 100):
    ax.text(x, v + 1, f"{v:.0f}%", ha="center", fontsize=8)
ax.set_xlabel("Продуктів у вузькій категорії в цій країні")
ax.set_ylabel("% продуктів D/E із заміною A/B")
ax.set_ylim(0, 105)
ax.set_title("Чим більший асортимент, тим частіше є заміна?")
save(fig, "x1_alt_vs_assortment")

rho, p = stats.spearmanr(country_summary["n_products"], country_summary["share_de_with_ab_alt"])
print(f"Країни: кореляція Спірмена між розміром асортименту і часткою заміни = {rho:.2f} (p = {p:.3f})")

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок 3.1.** Наявність заміни виявилась майже повністю залежною від розміру асортименту, бо у вузьких категоріях, де в країні менше 10 продуктів, заміну A або B я знайшла лише для 10% продуктів D або E, а в категоріях з понад тисячею продуктів уже для 96%. На рівні країн кореляція Спірмена між кількістю продуктів і часткою заміни склала 0,95, тож Франція лідирує не тому, що її продукти здоровіші, а тому, що в базі для неї найбільше продуктів. Це означає, що рекомендатор найкраще працюватиме у великих категоріях і великих країнах, а в малих частіше не знаходитиме заміни A або B.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3.2 Наскільки краща заміна
# MAGIC Для кожного продукту D/E я порівняла його склад з медіаною продуктів A/B у тій самій країні і вузькій категорії.

# COMMAND ----------

ab_med = (pf.filter("nutriscore_rank <= 2")
            .groupBy("country", "fine_key")
            .agg(*[F.percentile_approx(c, 0.5).alias(f"ab_{c}") for c in ["sugars_100g", "salt_100g", "sat_fat_100g"]]))

gain = (pf.filter("nutriscore_rank >= 4")
          .join(ab_med, ["country", "fine_key"])
          .select("analysis_category",
                  *[(F.col(c) - F.col(f"ab_{c}")).alias(f"d_{c}") for c in ["sugars_100g", "salt_100g", "sat_fat_100g"]])
          .groupBy("analysis_category")
          .agg(F.count("*").alias("n"),
               *[F.round(F.percentile_approx(f"d_{c}", 0.5), 2).alias(f"median_less_{c.replace('_100g', '')}")
                 for c in ["sugars_100g", "salt_100g", "sat_fat_100g"]])
          .orderBy(F.desc("median_less_sugars")))
gain_pd = gain.toPandas()
display(gain_pd)

g = gain_pd.set_index("analysis_category").sort_values("median_less_sugars")
fig, axes = plt.subplots(1, 3, figsize=(14, 8), sharey=True)
for ax, (col, title) in zip(axes, [("median_less_sugars", "Цукор"), ("median_less_salt", "Сіль"),
                                   ("median_less_sat_fat", "Насичені жири")]):
    ax.barh(g.index, g[col], color=["#38a169" if v > 0 else "#e53e3e" for v in g[col]])
    ax.axvline(0, color="#4a5568", lw=0.8)
    ax.set_title(title)
    ax.set_xlabel("г/100 г менше в заміні A/B")
fig.suptitle("На скільки менше в типовій заміні A/B, ніж у продукті D/E", fontweight="bold")
fig.tight_layout()
save(fig, "x2_substitution_gain")

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок 3.2.** Типова заміна A або B найсильніше зменшила цукор у солодких групах, на 55 г на 100 г у кондитерці, на 45 г у солодких намазках і на 38 г у шоколаді, а в шоколаді, сирах і печиві вона ще й давала на 8–20 г менше насичених жирів. У солоних групах виграш здебільшого стосувався солі та жирів, у середньому на 1–1,5 г солі менше в соусах, ковбасах, пасті й крекерах. Частина цих чисел пояснюється тим, що вузька категорія Open Food Facts іноді об'єднує різні за своєю суттю продукти, наприклад цукерки з підсолоджувачем і звичайні, сухі супи й готові до вживання або жирні й знежирені сири, тому для рекомендатора варто додатково перевіряти схожість продуктів, а не лише категорію.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3.3 Nutri-Score і NOVA

# COMMAND ----------

nova = (pf.dropDuplicates(["code"]).filter(F.col("nova_group").isNotNull())
          .groupBy("nova_group", "nutriscore_grade").count().toPandas())
nova_tab = nova.pivot(index="nova_group", columns="nutriscore_grade", values="count").fillna(0)
nova_share = nova_tab.div(nova_tab.sum(axis=0), axis=1) * 100
display(nova_share.round(1).reset_index())

fig, ax = plt.subplots(figsize=(7, 4))
bottom = np.zeros(nova_share.shape[1])
nova_colors = {1: "#38a169", 2: "#ecc94b", 3: "#ed8936", 4: "#c53030"}
for grp in nova_share.index:
    ax.bar([c.upper() for c in nova_share.columns], nova_share.loc[grp], bottom=bottom,
           color=nova_colors.get(int(grp), "#a0aec0"), label=f"NOVA {int(grp)}")
    bottom += nova_share.loc[grp].values
ax.set_ylabel("% продуктів")
ax.set_xlabel("Nutri-Score")
ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
ax.set_title("Ступінь обробки (NOVA) у кожному класі Nutri-Score", pad=25)
save(fig, "x3_nova_vs_nutriscore")

chi2, p_nova, _, _ = stats.chi2_contingency(nova_tab)
v_nova = np.sqrt(chi2 / (nova_tab.values.sum() * (min(nova_tab.shape) - 1)))
print(f"V Крамера (NOVA × Nutri-Score) = {v_nova:.3f}")
print(f"Частка ультраоброблених (NOVA 4) серед A/B: "
      f"{nova_tab.loc[4, ['a','b']].sum() / nova_tab[['a','b']].values.sum():.1%}")

# COMMAND ----------

# MAGIC %md
# MAGIC **Висновок 3.3.** Nutri-Score і ступінь обробки за шкалою NOVA пов'язані лише помірно, з V Крамера 0,24. Чим гірший Nutri-Score, тим більша частка ультраоброблених продуктів, від 37% у класі A до 83% у класі E, але навіть серед продуктів A або B майже половина, 47,2%, належить до групи NOVA 4. Отже, гарний Nutri-Score не гарантує мінімальної обробки, і це обмеження нашого підходу, бо рекомендатор оцінює склад продукту, а не те, наскільки його обробили.

# COMMAND ----------

# MAGIC %md
# MAGIC # Підсумок аналізу
# MAGIC
# MAGIC **Питання 1. Скільки є простору для покращення?** Багато, бо для 65,7% продуктів з Nutri-Score D або E у тій самій країні і вузькій категорії вже є продукт з A або B, найчастіше в напоях, хлібі, супах і пластівцях, а найрідше в шоколаді та випічці.
# MAGIC
# MAGIC **Питання 2. Чи важлива країна?** Майже ні, бо ефект країни слабкий і помітний лише в готових салатах, а те, чи знайдеться заміна, визначає розмір асортименту, з кореляцією 0,95.
# MAGIC
# MAGIC Простір для покращення справді великий, бо для 65,7% продуктів з Nutri-Score D або E у тій самій країні і вузькій категорії вже продається продукт з A або B. Найлегше знайти заміну в напоях, хлібі, супах, пластівцях і рослинних аналогах м'яса, а найважче в шоколаді та випічці, де вона є лише для третини продуктів. Цукор визначається насамперед типом продукту, а сіль переважно вибором конкретного продукту всередині групи, і тому для солі заміна в межах категорії особливо корисна. Країна впливає на склад слабко, лише в готових салатах ефект сильний, тоді як частіше знайти заміну можна там, де більший асортимент, як у Франції. Додатковий аналіз показав, що наявність заміни майже повністю визначає розмір асортименту, а гарний Nutri-Score не означає мінімальної обробки, бо майже половина продуктів A або B ультраоброблені.
# MAGIC
# MAGIC **Обмеження:** дані описують асортимент, а не продажі, тож висновків про те, що люди купують, я не робила. База наповнюється користувачами, і покриття країн нерівне, адже Франція дає половину всіх рядків.