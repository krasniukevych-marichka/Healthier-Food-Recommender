"""
Генерує AI/BI (Lakeview) дашборд `stay_healthy.lvdash.json` з gold-таблиць.

    python dashboard/build_dashboard.py [--catalog workspace]

Три сторінки:
1. Категорії   — питання 1: розкид нутрієнтів і Nutri-Score усередині груп, наявність заміни
2. Країни      — питання 2: як ті самі групи відрізняються між 8 країнами
3. Рекомендатор — питання 3: покриття й якість замін
"""

import argparse
import json
from pathlib import Path

CATEGORIES = {
    "yogurts": "Йогурти", "ice_creams": "Морозиво й сорбети", "dairy_desserts": "Молочні десерти",
    "plant_based_milks": "Рослинне молоко", "breakfast_cereals": "Сухі сніданки", "biscuits": "Печиво",
    "cakes": "Тістечка й торти", "pastries": "Випічка", "chocolates": "Шоколад", "bars": "Батончики",
    "confectionery": "Цукерки", "crisps": "Чипси", "crackers": "Крекери", "sweet_spreads": "Солодкі пасти",
    "juices": "Соки й нектари", "soft_drinks": "Солодкі напої", "cheeses": "Сири", "breads": "Хліб",
    "prepared_meats": "Мʼясні вироби", "meat_analogues": "Рослинні аналоги мʼяса",
    "salted_spreads": "Солоні пасти", "pastas": "Макарони", "pizzas": "Піца", "soups": "Супи",
    "prepared_salads": "Готові салати", "sauces": "Соуси", "ready_meals": "Готові страви",
}
COUNTRIES = {
    "France": "Франція", "Germany": "Німеччина", "Spain": "Іспанія", "Italy": "Італія",
    "United Kingdom": "Велика Британія", "Belgium": "Бельгія", "Switzerland": "Швейцарія",
    "Netherlands": "Нідерланди",
}
NUTRISCORE_COLORS = {"A": "#038141", "B": "#85BB2F", "C": "#FECB02", "D": "#EE8100", "E": "#E63E11"}
PCT = {"type": "number-percent", "decimalPlaces": {"type": "max", "places": 1}}


def case(col: str, mapping: dict) -> str:
    whens = " ".join(f"WHEN '{k}' THEN '{v}'" for k, v in mapping.items())
    return f"CASE {col} {whens} ELSE {col} END"


# ---------------------------------------------------------------- datasets

def datasets(g: str) -> list[dict]:
    cat = lambda c="analysis_category": case(c, CATEGORIES)  # noqa: E731
    cty = lambda c="country": case(c, COUNTRIES)  # noqa: E731
    top1 = f"(SELECT * FROM {g}.product_recommendations WHERE rank = 1)"

    sql = {
        # ---- Категорії
        "cat_kpi": f"""
            SELECT SUM(n_products) AS n_products,
                   SUM(n_products * share_ab) / SUM(n_products) AS share_ab,
                   SUM(n_products * share_de) / SUM(n_products) AS share_de,
                   SUM(n_products * share_de * share_de_with_ab_alt)
                     / SUM(n_products * share_de) AS share_de_with_ab_alt
            FROM {g}.category_stats""",
        "cat": f"""
            SELECT {cat()} AS category, n_products, share_ab, share_de,
                   share_has_better_alt, share_de_with_ab_alt,
                   sugars_p50, sugars_iqr, salt_p50, salt_iqr, sat_fat_p50, sat_fat_iqr
            FROM {g}.category_stats""",
        "cat_ns": f"""
            SELECT category, grade, share
            FROM (SELECT {cat()} AS category, share_a, share_b, share_c, share_d, share_e
                  FROM {g}.category_stats)
            LATERAL VIEW stack(5, 'A', share_a, 'B', share_b, 'C', share_c,
                                  'D', share_d, 'E', share_e) s AS grade, share""",
        "cat_nutr": f"""
            SELECT category, nutrient, stat, value
            FROM (SELECT {cat()} AS category, * FROM {g}.category_stats)
            LATERAL VIEW stack(12,
                'Цукор', '1) p10', sugars_p10, 'Цукор', '2) медіана', sugars_p50, 'Цукор', '3) p90', sugars_p90,
                'Сіль', '1) p10', salt_p10, 'Сіль', '2) медіана', salt_p50, 'Сіль', '3) p90', salt_p90,
                'Жир', '1) p10', fat_p10, 'Жир', '2) медіана', fat_p50, 'Жир', '3) p90', fat_p90,
                'Насичені жири', '1) p10', sat_fat_p10, 'Насичені жири', '2) медіана', sat_fat_p50,
                'Насичені жири', '3) p90', sat_fat_p90) s AS nutrient, stat, value""",
        # ---- Країни
        "cell": f"""
            SELECT {cat()} AS category, {cty()} AS country, n_products,
                   sugars_p50, salt_p50, sat_fat_p50, share_ab, share_de, share_de_with_ab_alt
            FROM {g}.category_country_stats""",
        "country_ns": f"""
            SELECT country, grade_group, share
            FROM (SELECT {cty()} AS country,
                         AVG(share_ab) AS ab, AVG(share_de) AS de
                  FROM {g}.category_country_stats GROUP BY country)
            LATERAL VIEW stack(2, 'A або B', ab, 'D або E', de) s AS grade_group, share""",
        "country_alt": f"""
            SELECT {cty()} AS country, SUM(n_products) AS n_products,
                   SUM(n_products * share_de * share_de_with_ab_alt)
                     / SUM(n_products * share_de) AS share_de_with_ab_alt
            FROM {g}.category_country_stats GROUP BY country""",
        "tests": f"""
            SELECT {cat()} AS category, n, cramers_v, epsilon2_sugar,
                   chi2_p_adj, kruskal_sugar_p_adj, effect
            FROM {g}.analysis_country_tests""",
        # ---- Рекомендатор
        "rec_kpi": f"""
            SELECT (SELECT COUNT(*) FROM {g}.product_recommendations) AS n_recommendations,
                   COUNT(*) AS n_sources,
                   COUNT(*) / (SELECT COUNT(*) FROM {g}.product_features) AS coverage_catalog,
                   AVG(CASE WHEN improvement_reason = 'better_nutriscore' THEN 1 ELSE 0 END)
                     AS share_better_nutriscore,
                   AVG(nutriscore_gain) AS mean_nutriscore_gain
            FROM {top1}""",
        "rec_cat": f"""
            SELECT {cat('p.analysis_category')} AS category, COUNT(*) AS n_products,
                   COUNT(t.source_code) / COUNT(*) AS coverage
            FROM {g}.product_features p
            LEFT JOIN {top1} t ON t.country = p.country AND t.source_code = p.code
            GROUP BY p.analysis_category""",
        "rec_transition": f"""
            SELECT source_nutriscore, recommended_nutriscore, COUNT(*) AS n
            FROM {top1} GROUP BY source_nutriscore, recommended_nutriscore""",
        "rec_reason": f"""
            SELECT CASE improvement_reason
                     WHEN 'better_nutriscore' THEN 'Кращий Nutri-Score'
                     ELSE 'Той самий Nutri-Score, нижча NOVA' END AS reason,
                   COUNT(*) AS n
            FROM {top1} GROUP BY improvement_reason""",
        "rec_examples": f"""
            SELECT {cty()} AS country, {cat()} AS category,
                   source_name, source_brand, source_nutriscore, source_sugars_100g,
                   recommended_name, recommended_brand, recommended_nutriscore,
                   recommended_sugars_100g, ROUND(cosine_similarity, 3) AS cosine_similarity
            FROM {top1}
            WHERE nutriscore_gain >= 2 AND cosine_similarity >= 0.9""",
    }
    names = {
        "cat_kpi": "Категорії: підсумок", "cat": "Категорії", "cat_ns": "Категорії: Nutri-Score",
        "cat_nutr": "Категорії: нутрієнти", "cell": "Група × країна",
        "country_ns": "Країни: A/B і D/E", "country_alt": "Країни: наявність заміни",
        "tests": "Країни: статистичні тести", "rec_kpi": "Рекомендатор: підсумок",
        "rec_cat": "Рекомендатор: покриття по групах", "rec_transition": "Рекомендатор: Nutri-Score до/після",
        "rec_reason": "Рекомендатор: причина", "rec_examples": "Рекомендатор: приклади",
    }
    out = []
    for name, query in sql.items():
        lines = [ln[12:] if ln.startswith(" " * 12) else ln.strip() for ln in query.strip("\n").split("\n")]
        out.append({"name": name, "displayName": names[name],
                    "queryLines": [ln + "\n" for ln in lines[:-1]] + [lines[-1]]})
    return out


# ---------------------------------------------------------------- widgets

_counter = 0


def _wname(prefix: str) -> str:
    global _counter
    _counter += 1
    return f"{prefix}_{_counter:02d}"


def frame(title, description=None):
    f = {"showTitle": True, "title": title}
    if description:
        f["showDescription"] = True
        f["description"] = description
    return f


def agg(col, fn="SUM"):
    return {"name": f"{fn.lower()}({col})", "expression": f"{fn}(`{col}`)"}


def dim(col):
    return {"name": col, "expression": f"`{col}`"}


def main_query(ds, fields, disaggregated=False):
    return [{"name": "main_query",
             "query": {"datasetName": ds, "fields": fields, "disaggregated": disaggregated}}]


def text(lines):
    return {"name": _wname("text"), "multilineTextboxSpec": {"lines": lines}}


def counter(ds, col, title, fmt=None, fn="SUM", description=None):
    value = {"fieldName": f"{fn.lower()}({col})", "displayName": title}
    if fmt:
        value["format"] = fmt
    return {"name": _wname("counter"), "queries": main_query(ds, [agg(col, fn)]),
            "spec": {"version": 2, "widgetType": "counter", "encodings": {"value": value},
                     "frame": frame(title, description)}}


def hbar(ds, cat_col, val_col, title, val_label, cat_label="Група", color=None,
         fmt=None, layout=None, sort=True, description=None):
    """Горизонтальні стовпці: категорії по осі Y, значення по X."""
    fields = [dim(cat_col), agg(val_col)]
    y = {"fieldName": cat_col, "scale": {"type": "categorical"}, "displayName": cat_label}
    if sort:
        y["scale"]["sort"] = {"by": "x-reversed"}
    x = {"fieldName": f"sum({val_col})", "scale": {"type": "quantitative"}, "displayName": val_label}
    if fmt:
        x["format"] = fmt
    enc = {"x": x, "y": y}
    if color:
        col_name, col_label, mappings = color
        fields.append(dim(col_name))
        enc["color"] = {"fieldName": col_name, "scale": {"type": "categorical"}, "displayName": col_label}
        if mappings:
            enc["color"]["scale"]["mappings"] = [{"value": k, "color": v} for k, v in mappings.items()]
    spec = {"version": 3, "widgetType": "bar", "encodings": enc, "frame": frame(title, description)}
    if layout:
        spec["mark"] = {"layout": layout}
    return {"name": _wname("bar"), "queries": main_query(ds, fields), "spec": spec}


def vbar(ds, x_col, val_col, title, x_label, val_label, color=None, fmt=None, layout=None,
         description=None):
    fields = [dim(x_col), agg(val_col)]
    y = {"fieldName": f"sum({val_col})", "scale": {"type": "quantitative"}, "displayName": val_label}
    if fmt:
        y["format"] = fmt
    enc = {"x": {"fieldName": x_col, "scale": {"type": "categorical", "sort": {"by": "y-reversed"}},
                 "displayName": x_label}, "y": y}
    if color:
        col_name, col_label, mappings = color
        fields.append(dim(col_name))
        enc["color"] = {"fieldName": col_name, "scale": {"type": "categorical"}, "displayName": col_label}
        if mappings:
            enc["color"]["scale"]["mappings"] = [{"value": k, "color": v} for k, v in mappings.items()]
        enc["x"]["scale"].pop("sort")
    spec = {"version": 3, "widgetType": "bar", "encodings": enc, "frame": frame(title, description)}
    if layout:
        spec["mark"] = {"layout": layout}
    return {"name": _wname("bar"), "queries": main_query(ds, fields), "spec": spec}


def heatmap(ds, x_col, y_col, val_col, title, x_label, y_label, val_label, fmt=None, description=None):
    color = {"fieldName": f"sum({val_col})", "scale": {"type": "quantitative"}, "displayName": val_label}
    if fmt:
        color["format"] = fmt
    return {
        "name": _wname("heatmap"),
        "queries": main_query(ds, [dim(x_col), dim(y_col), agg(val_col)]),
        "spec": {"version": 3, "widgetType": "heatmap",
                 "encodings": {"x": {"fieldName": x_col, "scale": {"type": "categorical"}, "displayName": x_label},
                               "y": {"fieldName": y_col, "scale": {"type": "categorical"}, "displayName": y_label},
                               "color": color},
                 "frame": frame(title, description)},
    }


def table(ds, columns, title, description=None):
    """columns: [(колонка, підпис, тип)] де тип — string | float | integer | percent."""
    cols = []
    for i, (name, label, kind) in enumerate(columns):
        numeric = kind != "string"
        c = {
            "fieldName": name, "booleanValues": ["false", "true"],
            "imageUrlTemplate": "{{ @ }}", "imageTitleTemplate": "{{ @ }}",
            "imageWidth": "", "imageHeight": "",
            "linkUrlTemplate": "{{ @ }}", "linkTextTemplate": "{{ @ }}",
            "linkTitleTemplate": "{{ @ }}", "linkOpenInNewTab": True,
            "type": {"string": "string", "integer": "integer"}.get(kind, "float"),
            "displayAs": "number" if numeric else "string",
            "visible": True, "order": 100000 + i, "title": name,
            "allowSearch": not numeric, "alignContent": "right" if numeric else "left",
            "allowHTML": False, "highlightLinks": False,
            "useMonospaceFont": False, "preserveWhitespace": False,
            "displayName": label,
        }
        if numeric:
            c["numberFormat"] = {"integer": "0,0", "percent": "0.0%"}.get(kind, "0.000")
        cols.append(c)
    return {
        "name": _wname("table"),
        "queries": main_query(ds, [dim(n) for n, _, _ in columns], disaggregated=True),
        "spec": {"version": 1, "widgetType": "table", "encodings": {"columns": cols},
                 "invisibleColumns": [], "allowHTMLByDefault": False, "itemsPerPage": 25,
                 "paginationSize": "default", "condensed": True, "withRowNumber": False,
                 "frame": frame(title, description)},
    }


def filter_widget(datasets_, col, label, multi=True):
    queries, fields = [], []
    for ds in datasets_:
        qn = f"filter_{ds}_{col}"
        queries.append({"name": qn, "query": {
            "datasetName": ds,
            "fields": [dim(col), {"name": f"{col}_associativity",
                                  "expression": "COUNT_IF(`associative_filter_predicate_group`)"}],
            "disaggregated": False}})
        fields.append({"fieldName": col, "displayName": label, "queryName": qn})
    return {"name": _wname("filter"), "queries": queries,
            "spec": {"version": 2,
                     "widgetType": "filter-multi-select" if multi else "filter-single-select",
                     "encodings": {"fields": fields}, "frame": frame(label)}}


def place(widget, x, y, w, h):
    return {"widget": widget, "position": {"x": x, "y": y, "width": w, "height": h}}


# ---------------------------------------------------------------- pages

def page_categories():
    ns = ("grade", "Nutri-Score", NUTRISCORE_COLORS)
    return {"name": "categories", "displayName": "Категорії", "pageType": "PAGE_TYPE_CANVAS", "layout": [
        place(text(["## Наскільки різняться продукти всередині однієї групи?",
                    "27 груп упакованих продуктів у 8 країнах Європи, Open Food Facts. "
                    "Кожен продукт враховано один раз."]), 0, 0, 6, 2),
        place(counter("cat_kpi", "n_products", "Продуктів у вибірці"), 0, 2, 2, 3),
        place(counter("cat_kpi", "share_de", "Частка Nutri-Score D або E", PCT), 2, 2, 2, 3),
        place(counter("cat_kpi", "share_de_with_ab_alt", "D/E продуктів, для яких є заміна A/B", PCT,
                      description="Та сама країна і вузька категорія"), 4, 2, 2, 3),
        place(hbar("cat_ns", "category", "share", "Розподіл Nutri-Score по групах", "Частка продуктів",
                   color=ns, fmt=PCT, sort=False), 0, 5, 3, 12),
        place(hbar("cat", "category", "share_de_with_ab_alt",
                   "Як часто для продукту D/E є заміна з A або B", "Частка D/E продуктів із заміною",
                   fmt=PCT, description="Та сама країна і вузька категорія Open Food Facts"), 3, 5, 3, 12),
        place(filter_widget(["cat_nutr"], "nutrient", "Нутрієнт", multi=False), 0, 17, 2, 2),
        place(text(["Стовпці показують 10-й перцентиль, медіану і 90-й перцентиль на 100 г. "
                    "Що довший розрив між p10 і p90, то більше вибір конкретного продукту змінює склад."]),
              2, 17, 4, 2),
        place(hbar("cat_nutr", "category", "value", "Розкид нутрієнта всередині груп, г на 100 г",
                   "г на 100 г", color=("stat", "Показник", None), layout="group", sort=False),
              0, 19, 6, 14),
        place(table("cat", [("category", "Група", "string"), ("n_products", "Продуктів", "integer"),
                            ("sugars_p50", "Цукор, медіана", "float"), ("sugars_iqr", "Цукор, IQR", "float"),
                            ("salt_p50", "Сіль, медіана", "float"), ("salt_iqr", "Сіль, IQR", "float"),
                            ("sat_fat_p50", "Нас. жири, медіана", "float"),
                            ("share_ab", "Частка A/B", "percent"), ("share_de", "Частка D/E", "percent"),
                            ("share_de_with_ab_alt", "D/E із заміною A/B", "percent")],
                    "Підсумок по групах"), 0, 33, 6, 10),
    ]}


def page_countries():
    return {"name": "countries", "displayName": "Країни", "pageType": "PAGE_TYPE_CANVAS", "layout": [
        place(text(["## Чи залежить склад продуктів від країни?",
                    "Ті самі групи продуктів у 8 країнах. Різниці статистично значущі, але здебільшого "
                    "слабкі: важливіше, який продукт обрати, ніж де його купувати."]), 0, 0, 6, 2),
        place(filter_widget(["cell", "tests"], "category", "Група продуктів"), 0, 2, 3, 2),
        place(vbar("country_ns", "country", "share", "Частка A/B і D/E (середнє по групах)", "Країна",
                   "Частка", color=("grade_group", "Nutri-Score",
                                    {"A або B": "#038141", "D або E": "#E63E11"}),
                   fmt=PCT, layout="group"), 0, 4, 3, 8),
        place(vbar("country_alt", "country", "share_de_with_ab_alt",
                   "Для скількох D/E продуктів є заміна A/B", "Країна", "Частка D/E із заміною", fmt=PCT,
                   description="Майже повністю залежить від розміру асортименту в базі (Спірмен 0,95)"),
              3, 4, 3, 8),
        place(heatmap("cell", "country", "category", "sugars_p50", "Медіана цукру, г на 100 г",
                      "Країна", "Група", "Цукор, г"), 0, 12, 3, 14),
        place(heatmap("cell", "country", "category", "share_ab", "Частка продуктів A або B",
                      "Країна", "Група", "Частка A/B", fmt=PCT), 3, 12, 3, 14),
        place(table("tests", [("category", "Група", "string"), ("n", "Продуктів", "integer"),
                              ("cramers_v", "V Крамера (Nutri-Score)", "float"),
                              ("epsilon2_sugar", "ε² (цукор)", "float"),
                              ("chi2_p_adj", "p χ² (BH)", "float"),
                              ("kruskal_sugar_p_adj", "p Краскела–Волліса (BH)", "float"),
                              ("effect", "Сила ефекту", "string")],
                    "Наскільки сильно країна впливає на склад",
                    "V < 0,1 і ε² < 0,01 — різниця практично несуттєва"), 0, 26, 6, 10),
    ]}


def page_recommender():
    return {"name": "recommender", "displayName": "Рекомендатор", "pageType": "PAGE_TYPE_CANVAS", "layout": [
        place(text(["## Чи можна автоматично знайти здоровішу заміну?",
                    "Заміна: та сама країна й вузька категорія, кращий Nutri-Score або той самий Nutri-Score "
                    "і нижча NOVA, схожість назви, категорії та складу (cosine) ≥ 0,80. "
                    "Ембедінги: paraphrase-multilingual-MiniLM-L12-v2."]), 0, 0, 6, 2),
        place(counter("rec_kpi", "n_recommendations", "Рекомендацій"), 0, 2, 2, 3),
        place(counter("rec_kpi", "coverage_catalog", "Продуктів із заміною (весь каталог)", PCT), 2, 2, 2, 3),
        place(counter("rec_kpi", "mean_nutriscore_gain", "Середнє покращення Nutri-Score, класів",
                      description="Для першої рекомендації"), 4, 2, 2, 3),
        place(hbar("rec_cat", "category", "coverage", "Частка продуктів, які отримали заміну",
                   "Покриття", fmt=PCT), 0, 5, 3, 12),
        place(heatmap("rec_transition", "recommended_nutriscore", "source_nutriscore", "n",
                      "Nutri-Score до і після заміни", "Після", "До", "Пар"), 3, 5, 3, 7),
        place(vbar("rec_reason", "reason", "n", "Чому продукт кращий (перша рекомендація)",
                   "Причина", "Продуктів"), 3, 12, 3, 5),
        place(filter_widget(["rec_examples"], "country", "Країна"), 0, 17, 3, 2),
        place(filter_widget(["rec_examples"], "category", "Група"), 3, 17, 3, 2),
        place(table("rec_examples", [
            ("country", "Країна", "string"), ("category", "Група", "string"),
            ("source_name", "Замість", "string"), ("source_brand", "Бренд", "string"),
            ("source_nutriscore", "NS", "string"), ("source_sugars_100g", "Цукор, г", "float"),
            ("recommended_name", "Спробуйте", "string"), ("recommended_brand", "Бренд ", "string"),
            ("recommended_nutriscore", "NS ", "string"), ("recommended_sugars_100g", "Цукор, г ", "float"),
            ("cosine_similarity", "Схожість", "float")],
            "Приклади сильних замін", "Покращення Nutri-Score щонайменше на 2 класи і схожість ≥ 0,90"),
            0, 19, 6, 12),
        place(text(["**Обмеження.** У відкладеній вибірці з 30 перших рекомендацій 15 замін оцінено як доречні, "
                    "12 як сумнівні й 3 як недоречні. Схожість тексту не гарантує той самий смак, формат "
                    "чи властивості (наприклад, «без глютену»)."]), 0, 31, 6, 2),
    ]}


def build(catalog: str) -> dict:
    g = f"{catalog}.gold"
    return {"datasets": datasets(g),
            "pages": [page_categories(), page_countries(), page_recommender()]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", default="workspace")
    args = parser.parse_args()
    out = Path(__file__).with_name("stay_healthy.lvdash.json")
    out.write_text(json.dumps(build(args.catalog), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ {out}")
