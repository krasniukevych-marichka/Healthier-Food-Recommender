# Stay Healthy · AI/BI дашборд

`stay_healthy.lvdash.json` — дашборд Databricks AI/BI на gold-таблицях, три сторінки:

| Сторінка | Питання | Що показує |
|---|---|---|
| Категорії | 1. Скільки простору для покращення? | розподіл Nutri-Score, розкид цукру/солі/жирів (p10–медіана–p90), частка D/E продуктів із заміною A/B |
| Країни | 2. Чи важить країна? | A/B і D/E по країнах, наявність заміни, теплові карти «група × країна», V Крамера та ε² |
| Рекомендатор | 3. Чи можна знайти заміну автоматично? | кількість рекомендацій, покриття по групах, Nutri-Score до/після, причини, приклади сильних замін |

Джерела: `gold.category_stats`, `gold.category_country_stats`, `gold.analysis_country_tests`, `gold.product_features`, `gold.product_recommendations`.

## Імпорт

Dashboards → стрілка біля **Create dashboard** → **Import dashboard from file** → `stay_healthy.lvdash.json`. Потім оберіть warehouse угорі й натисніть **Publish**.

## Зміни

Дашборд генерується скриптом, тож правте `build_dashboard.py` і перегенеровуйте:

```bash
python dashboard/build_dashboard.py              # каталог workspace
python dashboard/build_dashboard.py --catalog my_catalog
```

Після правок в UI Databricks можна експортувати дашборд (⋮ → Export) і замінити файл.
