"""
Stay Healthy · Healthier Food Recommender
Databricks App (Streamlit): користувач знаходить продукт і отримує здоровіші заміни
в тій самій країні з таблиць gold-шару.

Джерела даних:
- `gold.product_features`                   — продукт × країна: нутрієнти, Nutri-Score, NOVA
- `gold.product_recommendations`            — до 3 замін на продукт (cosine ≥ 0,80)
- `gold.product_recommendation_candidates`  — top-3 до порога; пояснюють, чому заміни немає

Режими:
- DATA_SOURCE=databricks (типово) — SQL warehouse, ресурс `sql-warehouse` у app.yaml
- DATA_SOURCE=local — parquet-файли з LOCAL_DATA_DIR через DuckDB (запасний варіант для демо)
"""

import html
import os
import re

import pandas as pd
import streamlit as st

# ---------------------------------------------------------------- налаштування

CATALOG = os.getenv("CATALOG", "workspace")
GOLD = f"{CATALOG}.gold"
DATA_SOURCE = os.getenv("DATA_SOURCE", "databricks").lower()
LOCAL_DATA_DIR = os.getenv("LOCAL_DATA_DIR", os.path.join(os.path.dirname(__file__), "data"))
MIN_COSINE = 0.80

FEATURES = f"{GOLD}.product_features"
RECS = f"{GOLD}.product_recommendations"
CANDIDATES = f"{GOLD}.product_recommendation_candidates"

COUNTRIES = {  # значення в gold -> підпис
    "France": "🇫🇷 Франція",
    "Germany": "🇩🇪 Німеччина",
    "Spain": "🇪🇸 Іспанія",
    "Italy": "🇮🇹 Італія",
    "United Kingdom": "🇬🇧 Велика Британія",
    "Belgium": "🇧🇪 Бельгія",
    "Switzerland": "🇨🇭 Швейцарія",
    "Netherlands": "🇳🇱 Нідерланди",
}

CATEGORIES = {
    "yogurts": "Йогурти",
    "ice_creams": "Морозиво й сорбети",
    "dairy_desserts": "Молочні десерти",
    "plant_based_milks": "Рослинне молоко",
    "breakfast_cereals": "Сухі сніданки",
    "biscuits": "Печиво",
    "cakes": "Тістечка й торти",
    "pastries": "Випічка",
    "chocolates": "Шоколад",
    "bars": "Батончики",
    "confectionery": "Цукерки",
    "crisps": "Чипси",
    "crackers": "Крекери",
    "sweet_spreads": "Солодкі пасти",
    "juices": "Соки й нектари",
    "soft_drinks": "Солодкі напої",
    "cheeses": "Сири",
    "breads": "Хліб",
    "prepared_meats": "М'ясні вироби",
    "meat_analogues": "Рослинні аналоги м'яса",
    "salted_spreads": "Солоні пасти",
    "pastas": "Макарони",
    "pizzas": "Піца",
    "soups": "Супи",
    "prepared_salads": "Готові салати",
    "sauces": "Соуси",
    "ready_meals": "Готові страви",
}

NUTRIENTS = [  # колонка, підпис
    ("sugars_100g", "Цукор"),
    ("salt_100g", "Сіль"),
    ("fat_100g", "Жир"),
    ("sat_fat_100g", "Насичені жири"),
]

NUTRISCORE_COLORS = {"A": "#038141", "B": "#85BB2F", "C": "#FECB02", "D": "#EE8100", "E": "#E63E11"}
NOVA_COLORS = {1: "#00AA00", 2: "#FFCC00", 3: "#FF6600", 4: "#E63E11"}
NOVA_LABELS = {
    1: "необроблений або мінімально оброблений",
    2: "кулінарний інгредієнт",
    3: "оброблений",
    4: "ультраоброблений",
}

st.set_page_config(page_title="Stay Healthy", page_icon="🥗", layout="wide")


# ---------------------------------------------------------------- доступ до даних

if DATA_SOURCE == "local":
    import duckdb

    @st.cache_resource
    def _duck():
        con = duckdb.connect()
        con.execute(f"ATTACH ':memory:' AS {CATALOG}")
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {GOLD}")
        for name in ("product_features", "product_recommendations",
                     "product_recommendation_candidates"):
            path = os.path.join(LOCAL_DATA_DIR, f"{name}.parquet")
            if not os.path.exists(path):  # parquet, записаний Spark, — це папка
                path = os.path.join(LOCAL_DATA_DIR, name, "*.parquet")
            con.execute(f"CREATE VIEW {GOLD}.{name} AS SELECT * FROM read_parquet('{path}')")
        return con

    def _run(query: str, params: dict) -> pd.DataFrame:
        duck_query = re.sub(r"(?<!:):(\w+)", r"$\1", query)  # :name -> $name
        return _duck().execute(duck_query, params).df()

else:
    from databricks import sql
    from databricks.sdk.core import Config

    @st.cache_resource
    def _connection():
        warehouse_id = os.getenv("DATABRICKS_WAREHOUSE_ID")
        if not warehouse_id:
            raise RuntimeError(
                "Не задано DATABRICKS_WAREHOUSE_ID. Додайте до аппки ресурс SQL warehouse "
                "з ключем `sql-warehouse` (див. app/README.md)."
            )
        cfg = Config()
        return sql.connect(
            server_hostname=cfg.host,
            http_path=f"/sql/1.0/warehouses/{warehouse_id}",
            credentials_provider=lambda: cfg.authenticate,
        )

    def _run(query: str, params: dict) -> pd.DataFrame:
        for attempt in (1, 2):
            try:
                with _connection().cursor() as cur:
                    cur.execute(query, params)
                    return cur.fetchall_arrow().to_pandas()
            except Exception:
                if attempt == 2:
                    raise
                _connection.clear()  # з'єднання могло закритися через простій


@st.cache_data(ttl=3600, show_spinner=False)
def run_query(query: str, params: dict | None = None) -> pd.DataFrame:
    return _run(query, params or {})


PRODUCT_COLUMNS = """
    code, country, product_name, brands, quantity, analysis_category, fine_key,
    upper(nutriscore_grade) AS nutriscore, nutriscore_rank, nova_group,
    sugars_100g, salt_100g, fat_100g, sat_fat_100g, energy_kcal_100g,
    has_ingredients, ingredients_text, n_in_fine, n_better_in_fine
"""


def search_by_name(country: str, text: str) -> pd.DataFrame:
    text = re.sub(r"[%_\\]", " ", text).strip()
    return run_query(
        f"""
        SELECT code, product_name, brands, quantity, upper(nutriscore_grade) AS nutriscore
        FROM {FEATURES}
        WHERE country = :country
          AND (product_name ILIKE :pattern OR brands ILIKE :pattern)
        ORDER BY CASE WHEN lower(product_name) LIKE :prefix THEN 0 ELSE 1 END,
                 length(product_name), product_name
        LIMIT 50
        """,
        {"country": country, "pattern": f"%{text}%", "prefix": f"{text.lower()}%"},
    )


def get_product(country: str, code: str) -> pd.Series | None:
    df = run_query(
        f"SELECT {PRODUCT_COLUMNS} FROM {FEATURES} WHERE country = :country AND code = :code",
        {"country": country, "code": code},
    )
    return None if df.empty else df.iloc[0]


def countries_with_code(code: str) -> list[str]:
    df = run_query(f"SELECT DISTINCT country FROM {FEATURES} WHERE code = :code", {"code": code})
    return sorted(df["country"].tolist())


def get_recommendations(country: str, code: str) -> pd.DataFrame:
    # LEFT JOIN: якщо product_features перерахували після рекомендатора,
    # назва й цукор лишаються з самої таблиці рекомендацій.
    return run_query(
        f"""
        SELECT r.rank, r.cosine_similarity, r.improvement_reason,
               r.recommended_code AS code,
               coalesce(p.product_name, r.recommended_name) AS product_name,
               coalesce(p.brands, r.recommended_brand) AS brands,
               p.quantity,
               upper(coalesce(p.nutriscore_grade, r.recommended_nutriscore)) AS nutriscore,
               coalesce(p.nova_group, r.recommended_nova) AS nova_group,
               coalesce(p.sugars_100g, r.recommended_sugars_100g) AS sugars_100g,
               p.salt_100g, p.fat_100g, p.sat_fat_100g, p.energy_kcal_100g
        FROM {RECS} r
        LEFT JOIN {FEATURES} p
          ON p.country = r.country AND p.code = r.recommended_code
        WHERE r.country = :country AND r.source_code = :code
        ORDER BY r.rank
        """,
        {"country": country, "code": code},
    )


def best_candidate_similarity(country: str, code: str) -> float | None:
    df = run_query(
        f"""
        SELECT max(cosine_similarity) AS best
        FROM {CANDIDATES}
        WHERE country = :country AND source_code = :code
        """,
        {"country": country, "code": code},
    )
    best = df["best"].iloc[0] if not df.empty else None
    return None if pd.isna(best) else float(best)


def best_in_category(country: str, fine_key: str, exclude_code: str, max_rank: int) -> pd.DataFrame:
    """До 5 продуктів тієї самої вузької категорії, не гірших за Nutri-Score."""
    return run_query(
        f"""
        SELECT {PRODUCT_COLUMNS}
        FROM {FEATURES}
        WHERE country = :country AND fine_key = :fine_key AND code <> :code
          AND nutriscore_rank <= :max_rank
        ORDER BY nutriscore_rank,
                 CASE WHEN nova_group BETWEEN 1 AND 4 THEN nova_group ELSE 5 END,
                 sugars_100g + salt_100g + sat_fat_100g
        LIMIT 5
        """,
        {"country": country, "fine_key": fine_key, "code": exclude_code, "max_rank": max_rank},
    )


# ---------------------------------------------------------------- допоміжне для UI

st.markdown(
    """
    <style>
      .ns-strip {display:inline-flex; border-radius:8px; overflow:hidden; vertical-align:middle;}
      .ns-strip span {width:26px; height:30px; display:flex; align-items:center;
                      justify-content:center; font-weight:700; color:white; opacity:.28;
                      font-size:15px;}
      .ns-strip span.on {opacity:1; width:36px; height:30px; font-size:20px;
                         box-shadow:0 0 0 2px white inset;}
      .nova {display:inline-flex; align-items:center; justify-content:center;
             width:30px; height:30px; border-radius:6px; color:white; font-weight:700;
             font-size:17px; vertical-align:middle; margin-left:6px;}
      .nova.unknown {background:#9e9e9e;}
      .badge-label {font-size:12px; color:#777; margin-right:4px; vertical-align:middle;}
      .muted {color:#777; font-size:14px;}
      .reason {display:inline-block; padding:2px 10px; border-radius:12px;
               background:#e8f5e9; color:#1b5e20; font-size:13px; font-weight:600;}
      .arrow {font-size:22px; color:#999; margin:0 6px; vertical-align:middle;}
    </style>
    """,
    unsafe_allow_html=True,
)


def esc(value) -> str:
    return html.escape("" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value))


def nutriscore_html(grade) -> str:
    grade = esc(grade).upper()
    cells = "".join(
        f'<span class="{"on" if g == grade else ""}" style="background:{c}">{g}</span>'
        for g, c in NUTRISCORE_COLORS.items()
    )
    return f'<span class="badge-label">Nutri-Score</span><span class="ns-strip">{cells}</span>'


def nova_value(value) -> int | None:
    try:
        v = int(value)
        return v if v in NOVA_COLORS else None
    except (TypeError, ValueError):
        return None


def nova_html(value) -> str:
    v = nova_value(value)
    if v is None:
        return '<span class="badge-label" style="margin-left:14px">NOVA</span><span class="nova unknown" title="невідомо">?</span>'
    return (f'<span class="badge-label" style="margin-left:14px">NOVA</span>'
            f'<span class="nova" style="background:{NOVA_COLORS[v]}" title="{NOVA_LABELS[v]}">{v}</span>')


def badges_html(row) -> str:
    return nutriscore_html(row["nutriscore"]) + nova_html(row["nova_group"])


def category_label(row) -> str:
    group = CATEGORIES.get(row.get("analysis_category"), row.get("analysis_category") or "")
    fine = (row.get("fine_key") or "").replace("-", " ")
    return f"{group} · {fine}" if fine and fine != row.get("analysis_category") else group


def subtitle(row) -> str:
    parts = [esc(row.get("brands")), esc(row.get("quantity"))]
    return " · ".join(p for p in parts if p)


def num(value: float, places: int = 2) -> str:
    return f"{value:.{places}f}".replace(".", ",")


def fmt_g(value) -> str:
    return "—" if value is None or pd.isna(value) else f"{value:.1f} г".replace(".", ",")


def nutrient_metrics(row, before=None):
    """Чотири нутрієнти на 100 г; якщо є `before`, показує різницю (менше = зелене)."""
    cols = st.columns(len(NUTRIENTS))
    for col, (key, label) in zip(cols, NUTRIENTS):
        value = row.get(key)
        delta = None
        if before is not None and not pd.isna(value) and not pd.isna(before.get(key)):
            diff = float(value) - float(before[key])
            delta = f"{diff:+.1f} г".replace(".", ",") if abs(diff) >= 0.05 else None
        col.metric(f"{label} / 100 г", fmt_g(value), delta=delta, delta_color="inverse")


def reason_text(rec, source) -> str:
    if rec["improvement_reason"] == "better_nutriscore":
        return f"Кращий Nutri-Score: {esc(source['nutriscore'])} → {esc(rec['nutriscore'])}"
    return (f"Той самий Nutri-Score, менше обробки: NOVA {esc(nova_value(source['nova_group']))}"
            f" → {esc(nova_value(rec['nova_group']))}")


# ---------------------------------------------------------------- блоки сторінки

def render_product_card(p):
    with st.container(border=True):
        st.markdown(f"### {esc(p['product_name'])}")
        st.markdown(f'<div class="muted">{subtitle(p)}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="muted">{esc(category_label(p))} · штрихкод {esc(p["code"])}</div>',
                    unsafe_allow_html=True)
        st.markdown(f"<div style='margin:12px 0'>{badges_html(p)}</div>", unsafe_allow_html=True)
        nutrient_metrics(p)


def render_recommendation(rec, source):
    with st.container(border=True):
        left, right = st.columns([3, 2])
        with left:
            st.markdown(f"**{int(rec['rank'])}. {esc(rec['product_name'])}**")
            st.markdown(f'<div class="muted">{subtitle(rec)}</div>', unsafe_allow_html=True)
            st.markdown(f'<div style="margin-top:6px"><span class="reason">{reason_text(rec, source)}</span></div>',
                        unsafe_allow_html=True)
        with right:
            st.markdown(
                f"<div style='white-space:nowrap'><span class='muted'>було</span><br>{badges_html(source)}</div>"
                f"<div style='white-space:nowrap;margin-top:6px'><span class='muted'>стане</span><br>{badges_html(rec)}</div>",
                unsafe_allow_html=True,
            )
        nutrient_metrics(rec, before=source)


def render_no_recommendation(p, country):
    eligible = bool(p["has_ingredients"]) and bool(str(p.get("ingredients_text") or "").strip())
    best_cos = best_candidate_similarity(country, p["code"]) if eligible else None
    rank = int(p["nutriscore_rank"]) if not pd.isna(p["nutriscore_rank"]) else None

    if not eligible:
        st.info(
            "**Модель не оцінювала цей продукт.** Для нього в Open Food Facts немає складу, "
            "а рекомендатор порівнює продукти за назвою, категорією й інгредієнтами."
        )
        title = "Продукти з найкращою оцінкою в цій категорії"
    elif best_cos is not None:
        st.info(
            f"**Здоровіші продукти є, але вони надто відрізняються від цього.** "
            f"Найсхожіший кращий продукт має схожість {num(best_cos)}, а ми показуємо заміни "
            f"лише від {num(MIN_COSINE)}, щоб вони справді підходили замість звичного."
        )
        title = "Найкращі продукти в цій категорії (без перевірки схожості)"
    elif rank == 1:
        st.success(
            "**Цей продукт уже має найвищий Nutri-Score A.** Серед схожих продуктів у цій "
            "країні немає жодного з таким самим Nutri-Score і меншим ступенем обробки (NOVA)."
        )
        title = "Інші продукти з найкращою оцінкою в цій категорії"
    else:
        st.warning(
            "**У цій країні немає продукту тієї самої категорії з кращим Nutri-Score** "
            "або з тим самим Nutri-Score і меншим ступенем обробки."
        )
        title = "Найкращі продукти в цій категорії"

        return  # кращих продуктів немає, список нічого не додасть

    best = best_in_category(country, p["fine_key"], p["code"], rank or 5)
    if best.empty:
        return
    st.markdown(f"#### {title}")
    for _, row in best.iterrows():
        with st.container(border=True):
            c1, c2 = st.columns([3, 2])
            c1.markdown(f"**{esc(row['product_name'])}**  \n"
                        f"<span class='muted'>{subtitle(row)}</span>", unsafe_allow_html=True)
            c2.markdown(badges_html(row), unsafe_allow_html=True)
            nutrient_metrics(row, before=p)


# ---------------------------------------------------------------- сторінка

st.title("🥗 Stay Healthy")
st.markdown("Знайдіть свій звичний продукт, а ми підкажемо схожий і здоровіший, "
            "який продається в тій самій країні.")

with st.sidebar:
    st.header("Пошук")
    country = st.selectbox("Країна", list(COUNTRIES), format_func=COUNTRIES.get)
    mode = st.radio("Шукати за", ["Назвою або брендом", "Штрихкодом"], horizontal=True)
    st.divider()
    st.caption(
        "Дані: Open Food Facts (ODbL), 8 країн Європи, 27 груп упакованих продуктів. "
        f"Заміни: та сама вузька категорія й країна, кращий Nutri-Score або нижча NOVA, "
        f"схожість назви та складу ≥ {num(MIN_COSINE)} "
        "(модель paraphrase-multilingual-MiniLM-L12-v2)."
    )
    st.caption("Схожість за текстом не гарантує той самий смак чи властивості "
               "(наприклад, «без глютену»). Перевіряйте етикетку.")

selected_code = None
try:
    if mode == "Назвою або брендом":
        text = st.text_input("Назва продукту або бренд",
                             placeholder="наприклад, granola, Nutella, Activia")
        if len(text.strip()) >= 2:
            with st.spinner("Шукаємо…"):
                found = search_by_name(country, text)
            if found.empty:
                st.warning(f"У країні «{COUNTRIES[country]}» нічого не знайдено. "
                           "Спробуйте іншу назву, мову оригіналу або бренд.")
            else:
                def label(r):
                    parts = [r["product_name"], r["brands"] or "без бренду"]
                    if isinstance(r["quantity"], str) and r["quantity"].strip():
                        parts.append(r["quantity"])
                    return " · ".join(map(str, parts)) + f" · Nutri-Score {r['nutriscore']}"

                labels = {r["code"]: label(r) for _, r in found.iterrows()}
                st.caption(f"Знайдено: {len(found)}{' (показано перші 50)' if len(found) == 50 else ''}")
                selected_code = st.selectbox("Оберіть продукт", list(labels), format_func=labels.get)
    else:
        code = st.text_input("Штрихкод (EAN)", placeholder="наприклад, 3017620422003")
        code = re.sub(r"\D", "", code)
        if code:
            selected_code = code

    if selected_code:
        product = get_product(country, selected_code)
        if product is None:
            elsewhere = countries_with_code(selected_code)
            if elsewhere:
                st.warning("Цього продукту немає в базі для обраної країни. Він є для: "
                           + ", ".join(COUNTRIES.get(c, c) for c in elsewhere) + ".")
            else:
                st.warning("Продукт із таким штрихкодом не знайдено. У базі лише продукти з "
                           "повною таблицею поживності в 27 групах і 8 країнах.")
        else:
            render_product_card(product)
            recs = get_recommendations(country, selected_code)
            st.markdown("## Замість цього → спробуйте")
            if recs.empty:
                render_no_recommendation(product, country)
            else:
                for _, rec in recs.iterrows():
                    render_recommendation(rec, product)
except Exception as exc:  # показуємо помилку зрозуміло, а не трейсбеком
    st.error("Не вдалося отримати дані. Перевірте, що SQL warehouse запущено "
             "і аппка має права на читання таблиць gold (див. app/README.md).")
    with st.expander("Технічні деталі"):
        st.exception(exc)
