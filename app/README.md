# Stay Healthy · аппка

Streamlit-аппка для Databricks Apps. Користувач обирає країну, знаходить продукт за назвою, брендом або штрихкодом і отримує до трьох здоровіших замін: Nutri-Score і NOVA до/після, цукор, сіль, жир і насичені жири на 100 г з різницею. Якщо заміни немає, аппка пояснює чому і показує найкращі продукти тієї самої вузької категорії.

Читає gold-таблиці через SQL warehouse, нічого не перераховує:

| Таблиця | Для чого |
|---|---|
| `gold.product_features` | пошук, картка продукту, нутрієнти |
| `gold.product_recommendations` | заміни (cosine ≥ 0,80) |
| `gold.product_recommendation_candidates` | пояснення «є кращі, але недостатньо схожі» |

## Розгортання в Databricks Apps

1. **Код у workspace.** Workspace → Create → Git folder → URL репозиторію. Або завантажте папку `app/`.
2. **Створити аппку.** Compute → Apps → Create app → Custom, назва `stay-healthy`.
   На кроці *App resources* → Add resource → **SQL warehouse** (Serverless Starter Warehouse),
   permission **Can use**, resource key **`sql-warehouse`**. Create.
3. **Дати аппці доступ до gold.** На сторінці аппки скопіюйте ID її service principal
   (Authorization / App service principal) і виконайте в SQL Editor:
   ```sql
   GRANT USE CATALOG ON CATALOG workspace TO `<application-id>`;
   GRANT USE SCHEMA  ON SCHEMA  workspace.gold TO `<application-id>`;
   GRANT SELECT      ON SCHEMA  workspace.gold TO `<application-id>`;
   ```
4. **Deploy.** Кнопка Deploy → source code path: `/Workspace/Users/<ви>/Healthier-Food-Recommender/app`.
   Або з CLI: `databricks apps deploy stay-healthy --source-code-path /Workspace/Users/<ви>/Healthier-Food-Recommender/app`.

Перед демо відкрийте аппку заздалегідь: warehouse і аппка у Free Edition можуть зупинятися після простою, а перший запит після запуску триває довше.

Інший каталог: змініть `CATALOG` в `app.yaml`.

## Запасний варіант: локально

Якщо Databricks недоступний під час захисту:

1. У Databricks запустіть `app/export_local_data.py` — він запише три таблиці в `/Volumes/workspace/gold/reports/app_data/`.
2. Завантажте папки `product_features`, `product_recommendations`, `product_recommendation_candidates` у `app/data/`.
3. Запустіть:
   ```bash
   pip install -r app/requirements-local.txt
   DATA_SOURCE=local streamlit run app/app.py
   ```
