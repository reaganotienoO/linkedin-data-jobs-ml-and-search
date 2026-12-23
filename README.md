# LinkedIn Data Jobs: Analysis, Role Classification and Semantic Search

An end-to-end analysis of **12,217 LinkedIn data science job postings** (Kaggle, January 2024): cleaning and validating the data, exploring the job market, classifying roles with machine learning, and building a semantic search engine over the job descriptions.

**Tools:** Python, pandas, scikit-learn, sentence-transformers, FAISS, matplotlib, seaborn, Google Colab

## Notebooks

| Week | Topic | Colab | File |
|---|---|---|---|
| 1 | Data foundation: load, join, validate, clean, explore, visualise | [Open in Colab](https://colab.research.google.com/drive/1tusC7V19k9r5XO91dnn7jPDOt_acQA12?usp=sharing) | `notebooks/01_data_foundation.ipynb` |
| 2 | Model and semantic search: role classifier and embedding-based retrieval | [Open in Colab](https://colab.research.google.com/drive/11Xc4jnn6EHjEUwTgtef6IWZqwQksK5Wz?usp=sharing) | `notebooks/02_model_and_retrieval.ipynb` |

## Dataset

Kaggle: [Data Science Job Postings and Skills](https://www.kaggle.com/datasets/asaniczka/data-science-job-postings-and-skills)

| File | Content | Rows | Join key |
|---|---|---|---|
| `job_postings.csv` | title, company, location, level, type, dates | 12,217 | `job_link` |
| `job_skills.csv` | comma-separated skills per posting | 12,217 | `job_link` |
| `job_summary.csv` | full job description text | 12,217 | `job_link` |

The files are not stored in this repo because of their size. Download them from Kaggle and place them in `data/` (or in `/content/` when using Colab).

## Week 1: key findings

- **Only 58% of postings are core data roles.** The scraper searched 711 job positions, so the data also contains database administrators, data-centre technicians and medical lab scientists.
- **Analysts and engineers outnumber data scientists:** 2,180 Data/BI analyst, 1,898 data engineer and 921 data scientist postings.
- **The sample is US-heavy:** 84.3% of postings are in the US. California (1,307), Texas (871) and Virginia (690) lead.
- **Hiring skews senior.** Only 2.7% of titles signal a junior or entry-level role, and about half are Senior or above.
- **Python (38.9%) and SQL (37.0%) are the most requested skills.** Spark and AWS point to engineering roles, and data visualisation points to analyst roles.

![Role families](job%20postings.png)
![Geography](postings%20by%20country.png)
![Seniority by role](mixed%20core%20roles.png)

### Data quality and cleaning

| Check | Result |
|---|---|
| Missing values | 5 postings with no skills (0.04%), 1 with no location (0.008%) |
| Exact duplicates | None. Every `job_link` is unique |
| Near-duplicates | 1,368 rows (11.2%) share title, company and location; 752 flagged as reposts, not deleted |
| Date range | 12 to 17 January 2024 (6 days), so this is a snapshot, not a time series |
| Low-signal columns | `job_level` has 2 values; `job_type` is 99.8% "Onsite" |

Raw columns are never overwritten. Cleaned versions are added as new columns (`title_clean`, `role_family`, `seniority_title`, `country`, `city`, `region`, `skills_list`), and every decision is logged in the notebook.

## Week 2: model and semantic search

**Model.** Predict a posting's role family (six classes) from the job summary text only, so the job title cannot leak the label.
- Fair split: 80/20, stratified by class and grouped by title and company, so reposts never appear in both train and test.
- Baseline: TF-IDF + logistic regression. Improvement: tuned TF-IDF (bigrams, sublinear weighting) + linear SVM with balanced class weights, chosen by grouped cross-validation on the training set only.
- Metrics: macro-F1 (main), accuracy, per-class precision and recall, confusion matrix, and analysis of wrong predictions.

**Retrieval.** Job summaries are cut into 150-word chunks with 30 words of overlap, embedded with `all-MiniLM-L6-v2`, and indexed with FAISS. Twelve queries test skills, role types, domains, requirements and working conditions. Results are judged for relevance in the notebook.

<!-- After the final rerun, add the Week 2 scores here, for example: baseline macro-F1, improved macro-F1, mean precision@5 -->
Scores, error analysis and search results are in the notebook outputs.

## Repository structure

```
├── README.md
├── requirements.txt
├── notebooks/     Week 1 and Week 2 notebooks (with outputs)
├── figures/       exported charts
├── results/       misclassified_examples.csv
├── reports/       working notes and project write-up
└── data/          see data/README.md (raw files not stored)
```

## How to run

1. Download the three CSV files from Kaggle.
2. Open a notebook in Google Colab and upload the CSVs to `/content/`, or run locally with `pip install -r requirements.txt` and place the files in `data/`.
3. Use a GPU runtime for the Week 2 embedding step (Runtime, then Change runtime type, then T4).
4. Run all cells.

## Author

**Reagan Odhiambo Otieno**, Data Analyst, Nairobi, Kenya
[Portfolio](https://reaganotienoo.github.io) | [LinkedIn](https://linkedin.com/in/reagan-odhiambo-otieno1)
