# Better Choice: A Healthier Food Recommender

**Big Data Final Project · Track 1 (Data Engineering, Analytics & ML) · UCU**
**Team SOVM:** Mariia Krasniukevych, Sofia Trush, Viktoriia Khimiak, Olga Kaplysh

📊 **Presentation:** https://canva.link/qzwgm1ich8s4x14

> For any packaged food product, find a **similar but healthier** alternative that is **sold in the same country**: “instead of this, try that”.


## Contents

1. [Problem and motivation](#1-problem-and-motivation)
2. [Research questions](#2-research-questions)
3. [Data](#3-data)
4. [Architecture](#4-architecture)
5. [Repository structure](#5-repository-structure)
6. [Pipeline: notebooks and tables](#6-pipeline-notebooks-and-tables)
7. [How to run](#7-how-to-run)
8. [Key findings](#8-key-findings)
9. [Data product](#9-data-product)
10. [Limitations](#10-limitations)
11. [Challenges and lessons learned](#11-challenges-and-lessons-learned)
12. [Team](#12-team)
13. [Use of AI assistants](#13-use-of-ai-assistants)
14. [References and data sources](#14-references-and-data-sources)


## 1. Problem and motivation

Shoppers often want to eat healthier but don’t know what to buy instead of their usual products.

- **Nutri-Score** grades a product from A to E, but it doesn’t suggest a healthier alternative.
- Comparing dozens of similar products by sugar, salt and fat **takes too long**.
- So shoppers **keep buying the same thing**.

We turn the Open Food Facts database into a system that, for any product, suggests up to three healthier products of the same kind that are sold in the same country.

**Audience:** everyday shoppers, people who watch their diet, journalists and consumer protection organisations.

## 2. Research questions

| # | Question | Answered in |
|---|---|---|
| 1 | **How much room for improvement is there within a category?** How widely do sugar, salt, saturated fat and Nutri-Score vary inside the same group, and how often does a healthier alternative exist? | `06_analysis` |
| 2 | **Do product composition and healthier options differ between European countries?** | `06_analysis` |
| 3 | **Can a model find a good replacement automatically?** A product that is genuinely similar but clearly healthier. | `07_recommender` |

## 3. Data

**Source:** [Open Food Facts](https://world.openfoodfacts.org/data), an open, crowdsourced database of packaged food products. Licence: **ODbL**.

- Full dump: **4.83 M products** in Parquet ([Hugging Face mirror](https://huggingface.co/datasets/openfoodfacts/product-database)).
- Daily delta files for the last 14 days in JSONL ([index](https://static.openfoodfacts.org/data/delta/index.txt)).
- For each product: name, brand, countries, category tags, nutrients per 100 g, Nutri-Score (A–E), NOVA processing group (1–4), ingredients.

**Scope, chosen in the EDA (`02_eda`):**

- **8 countries:** France, Germany, Spain, Italy, United Kingdom, Belgium, Switzerland, Netherlands. Rule: at least 150 usable products in every one of the 27 groups. Poland, Portugal and Austria were dropped (under 100 products in several groups).
- **27 product groups** (`analysis_category`): processed, packaged products whose recipe sets sugar, salt and fat, with many brands on the shelf, for example yogurts, breakfast cereals, biscuits, chocolates, sauces, breads, cheeses. Unprocessed single-ingredient foods (oil, fresh meat, nuts, honey) are out of scope.
- **Two levels of category:** `analysis_category` for charts, tests and the dashboard; `fine_category`, the most specific Open Food Facts category, for the recommender.

**From the dump to clean data:**

| Stage | Products |
|---|---|
| Full dump | 4.83 M |
| In scope: 8 countries, 27 groups | ≈ 606 K |
| Complete: name, 4 key nutrients, Nutri-Score | ≈ 497 K |
| Clean, after quality rules | ≈ 484–498 K |
| Silver rows (product × country) | 547,873 |

**Cleaning rules (`config.QUALITY_RULES`):** deduplicate by barcode (newest record), has a name; has sugar, salt, fat and saturated fat per 100 g; Nutri-Score A–E; not discontinued; no Open Food Facts nutrition-error flags; each key nutrient within 0–100 g; saturated fat ≤ fat and sugar ≤ carbohydrates; fat + carbs + protein + salt ≤ 105 g; energy ≤ 900 kcal; salt above 25 g only in sauces and soups.

## 4. Architecture

```
Open Food Facts ──► Bronze ──► Silver ──► Gold ──► Recommender ──► Dashboard + App
 (dump + daily     raw, cut     clean,     features,  embeddings,    AI/BI dashboard,
  deltas)          to scope,    product ×  stats by   top-3 swaps,   Streamlit app
                   1 row per    country    group and  MLflow
                   barcode                 country
```

- **Platform:** Databricks lakehouse; bronze, silver and gold are **Delta tables** in **Unity Catalog** (catalog `workspace`, schemas `bronze`, `silver`, `gold`). Raw files live in the volume `bronze.raw`.
- **Medallion layers:** bronze keeps the source as it was, so cleaning rules can change and be rerun; each later layer is rebuilt from the one before.
- **Automation:** one Databricks Workflows job runs the chain every day at 06:00 (Europe/Kyiv).
- **Reproducibility:** all notebooks are in this repository; scope, paths and cleaning rules are in one shared `config.py`; every layer ends with assertions.
- **Experiment tracking:** the recommender logs parameters, metrics and examples to **MLflow**.

## 5. Repository structure

```
.
├── config.py                  # shared settings: catalog, paths, countries, 27 groups, cleaning rules, helpers
├── 00_setup.py                # catalog, schemas bronze/silver/gold, raw volume, ingest log
├── 01_raw_download.py         # full Parquet dump from Hugging Face → volume
├── 02_eda.py                  # EDA of the raw dump: scope choice and cleaning rules
├── 03_bronze.py               # full dump → bronze.products (one-off)
├── 03_bronze_daily_delta.py   # daily delta files → MERGE into bronze.products
├── 04_silver.py               # bronze → silver.products (+ stratified sample)
├── 05_gold.py                 # silver → gold features and statistics
├── 06_analysis.py             # answers to questions 1 and 2, charts and tests
├── 07_recommender.py          # embeddings, top-3 healthier swaps, evaluation, MLflow
├── dashboard/                 # Databricks AI/BI dashboard (stay_healthy.lvdash.json + generator)
├── app/                       # Streamlit app for Databricks Apps
└── requirements.txt           # Python dependencies of the notebooks
```

## 6. Pipeline: notebooks and tables

| Notebook | Reads | Writes | What it does |
|---|---|---|---|
| `00_setup` | — | `bronze`, `silver`, `gold` schemas, `bronze.raw` volume, `bronze.ingest_log` | Creates the project structure, safe to rerun. |
| `01_raw_download` | Hugging Face | `/Volumes/…/bronze/raw/full/food.parquet` | Streams the multi-GB dump, checks size and key columns, logs the download. |
| `02_eda` | raw dump | figures in `silver.reports` | Chooses countries and groups, measures missing values, impossible values, duplicates and units, builds the cleaning funnel. |
| `03_bronze` | raw dump | `bronze.products` | Cuts the dump to scope, one row per barcode, raw schema kept. |
| `03_bronze_daily_delta` | delta index | `bronze.products`, `bronze.ingest_log` | Downloads only new delta files, converts JSONL to the bronze schema, MERGE by barcode: insert new, update newer, delete products that left our scope. |
| `04_silver` | `bronze.products` | `silver.products`, `silver.products_sample` | Flattens, assigns groups, applies the 11 quality rules, one row per product × country, checks keys, nulls and ranges. |
| `05_gold` | `silver.products` | `gold.product_features`, `gold.category_stats`, `gold.category_country_stats` | Product features and ready-made statistics (see below). |
| `06_analysis` | gold tables | `gold.analysis_country_tests`, figures in `gold.reports` | Questions 1 and 2. |
| `07_recommender` | `gold.product_features` | `gold.product_embeddings`, `gold.product_recommendation_candidates`, `gold.product_recommendations` | Question 3: embeddings, swap search, evaluation, MLflow. |

**Gold tables:**

| Table | Grain | Content |
|---|---|---|
| `product_features` | product × country | composition, Nutri-Score, NOVA; rank of sugar, salt and saturated fat within the group in that country; number of products in the same narrow category and how many of them have a better Nutri-Score; whether an A/B product exists there (`has_ab_alt_in_fine`); `embedding_text` for the model |
| `category_stats` | group (each product once) | quantiles p10–p90 of key nutrients, shares of A–E, share of D/E products with an A/B swap |
| `category_country_stats` | group × country | the same, per country |
| `analysis_country_tests` | group | χ², Cramér’s V, Kruskal–Wallis, ε², Benjamini–Hochberg-adjusted p-values |
| `product_embeddings` | barcode | 384-dimensional vector, text hash and model revision |
| `product_recommendations` | product × country × rank | up to three swaps with cosine ≥ 0.80, scores before and after, reason |

## 7. How to run

**Requirements:** a Databricks workspace with Unity Catalog and serverless compute (Free Edition works), a GitHub account.

1. **Get the code.** In Databricks: Workspace → Create → **Git folder** → this repository’s URL.
2. **Catalog.** In `config.py` set `CATALOG` to a catalog you can write to (we use `workspace`). In `00_setup` and `01_raw_download` set the same value in the `catalog` widget.
3. **One-off load**, in order: `00_setup` → `01_raw_download` → `03_bronze` → `04_silver` → `05_gold` → `06_analysis` → `07_recommender`. `02_eda` is optional: it documents the scope and rules, which are already in `config.py`.
4. **Daily job** (Jobs & Pipelines → Create job), serverless tasks:
   ```
   bronze_delta (03_bronze_daily_delta) → silver (04_silver) → gold (05_gold)
                                                            ├─► analysis (06_analysis)
                                                            └─► recommender (07_recommender)
   ```
   Schedule: daily at 06:00. Embeddings are reused when a product’s text has not changed, so daily runs only encode new or edited products.
5. **Dashboard:** see [`dashboard/README.md`](dashboard/README.md). Dashboards → Import dashboard from file → `stay_healthy.lvdash.json` → choose a warehouse → Publish.
6. **App:** see [`app/README.md`](app/README.md). Compute → Apps → Create app, add a SQL warehouse resource, grant the app read access to `gold`, deploy from `app/`. A local fallback with DuckDB is described there.

No secrets or API keys are stored in the repository; the app reads its warehouse ID from the Databricks Apps resource.

## 8. Key findings

### Question 1: room for improvement

- **62% of products score D or E**, only 13% score A or B.
- **For 65.7% of D/E products**, the same country and narrow category already has a product graded A or B. Swaps are almost always available in soft drinks (94%), meat analogues (93%), breads (93%), soups (92%) and breakfast cereals (90%), and rare in chocolates (34%) and pastries (35%).
- **Sugar depends on what you buy, salt on which one you pick:** the product group explains 75% of the spread in sugar (η² = 0.75) but only 29% in salt; 71% of the spread in salt is inside a group.
- **A swap pays off:** compared with the typical A/B product of the same kind, a D/E product has about 55 g more sugar per 100 g in confectionery, 38 g more sugar and 20 g more saturated fat in chocolate, and about 1–1.5 g more salt in sauces and cured meats.

### Question 2: the role of the country

- **The country barely matters.** Averaged over the 27 groups, the share of A/B products ranges from 14.6% (Germany) to 22.8% (United Kingdom).
- With hundreds of thousands of products every test is significant, so we judged by **effect size**: Cramér’s V for Nutri-Score × country is 0.05–0.14 in 26 of 27 groups. The one stronger effect is prepared salads (V = 0.17).
- **What matters is the size of the assortment.** With fewer than 10 similar products in a country, a swap exists for 10% of D/E products; with 1,000 or more, for 96%. That is why France finds a swap for 78% of D/E products and the Netherlands for 55%, although Dutch products are no less healthy.

### Extra: Nutri-Score vs processing

- **47% of A/B products are ultra-processed** (NOVA 4); Nutri-Score and NOVA agree only moderately (Cramér’s V = 0.24). The recommender therefore uses NOVA as a tie-breaker.

### Question 3: the recommender

- **Method:** `embedding_text` (name, category, ingredients) is encoded with the multilingual sentence model `paraphrase-multilingual-MiniLM-L12-v2` into 384-dimensional normalised vectors for 270,667 products. Candidates must be in the same country and narrow category and have a better Nutri-Score, or the same score and a lower NOVA. The three most similar by cosine similarity are kept if similarity ≥ 0.80.
- **Coverage:** 84.1% of eligible product × country pairs have at least one candidate before the similarity filter; **60.4%** (187,472 of 310,347) have a recommendation at cosine ≥ 0.80, which is 33.8% of the whole catalogue. In total 472,602 recommendations.
- **Improvement:** 75.9% of first recommendations have a better Nutri-Score, by 0.93 grade on average; the rest have the same score and a lower NOVA.
- **Quality check:** of 30 first recommendations from a held-out set, reviewed with AI assistance, 15 were judged appropriate, 12 doubtful and 3 inappropriate. Doubts come from taste, format or special properties such as “gluten-free”.

## 9. Data product

- **AI/BI dashboard** (`dashboard/`), three pages on the gold tables: **Categories** (question 1), **Countries** (question 2), **Recommender** (question 3).
- **Streamlit app** (`app/`) in Databricks Apps: choose a country, search a product by name, brand or barcode and get up to three healthier swaps with Nutri-Score, NOVA and nutrients before and after. If there is no swap, the app explains why and shows the best products of the same narrow category.

## 10. Limitations

- **Products, not sales:** the data describes what is on the shelf, not what people buy, so we draw no conclusions about diets.
- **Crowdsourced data:** gaps and errors remain; coverage is uneven, France is about half of the silver rows, and Ukraine is too thin to include.
- **Nutri-Score only:** it ignores processing and sweeteners, so some “healthier” swaps are diet drinks or ultra-processed foods.
- **Ingredients are missing** for about 43% of products, so similarity relies on name and category first.
- **Narrow categories can be too broad** (for example dry and ready-to-eat soups, or “groceries”), which is why the model checks text similarity and splits “groceries” by group.
- **Small quality check:** swap quality rests on 30 pairs reviewed with an AI assistant, not on real shoppers.
- Daily deltas do not include products deleted from Open Food Facts; they stay in bronze until the next full reload.

## 11. Challenges and lessons learned

| Challenge | What we did |
|---|---|
| Crowdsourced errors, e.g. 5,446 g of salt per 100 g (milligrams typed as grams) | Physical plausibility rules plus Open Food Facts’ own error flags |
| Categories are nested and uneven | 27 groups for analysis, the narrow category for the recommender, “groceries” split by group |
| France holds a large share of the data | Countries chosen by data coverage; compare shares and medians, not counts; equal weight per group |
| Every statistical test is significant on 500 K rows | Report effect sizes (Cramér’s V, ε², η²) and adjust p-values |
| Similar text is not always the same product | Similarity threshold 0.80 and a held-out manual check |
| Tables live in the workspace, not in git | One shared workspace and catalog for the whole team |

**Lessons:** take cleaning rules from the EDA, keep them in one config, and check every layer with assertions; this made reruns and handovers between four people painless.

## 12. Team

| Member | Contribution |
|---|---|
| [name] | EDA, bronze, daily deltas, silver, job |
| Sofia Trush | Gold layer, analysis (questions 1 and 2) |
| [name] | Recommender (question 3), MLflow |
| [name] | Dashboard and app |

## 13. Use of AI assistants

In line with the course rules, we disclose how AI assistants were used. All results were run, checked and interpreted by the team.

- **Claude:** help with writing code, with drafting presentation slides and this README.
- **Recommender evaluation:** the held-out check of 30 recommendations was AI-assisted, as stated in `07_recommender` and in the limitations.
- [Other team members: add the tools you used and what for.]

## 14. References and data sources

- Open Food Facts, product database and daily deltas: https://world.openfoodfacts.org/data (ODbL)
- Open Food Facts Parquet dump on Hugging Face: https://huggingface.co/datasets/openfoodfacts/product-database
- Sentence model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
- Nutri-Score: https://www.santepubliquefrance.fr/en/nutri-score
- NOVA classification: Monteiro C. A. et al., *Ultra-processed foods: what they are and how to identify them*, Public Health Nutrition, 2019
- Regulation (EU) No 1169/2011, Annex V (products exempt from nutrition labelling), used to justify excluding honey
- Libraries: PySpark and Delta Lake (Databricks), pandas, NumPy, SciPy, Matplotlib, sentence-transformers, MLflow, Streamlit, Databricks SQL Connector
