# Beyond the center-periphery divide: a multi-level model of nineteenth-century book culture

<a href="https://chc.au.dk"><img src="https://github.com/centre-for-humanities-computing/intra/raw/main/images/onboarding/CHC_logo-turquoise-full-name.png" width="25%" align="right"/></a>

###

This repository contains code for data extraction, cleaning, classification, and analysis for the paper:

[Anonymous]. (under review). *Beyond the center-periphery divide: a multi-level model of nineteenth-century book culture*.


## Useful directions 📌

- `/src/batching` contains scripts for extracting book titles and authors from raw newspaper advertisements using a large language model
- `/src/cleaning` contains scripts for cleaning and normalizing extracted titles and author names
- `/src/train_category_classifier.py` trains the TF-IDF logistic regression classifier for subject categories
- `/src/analyze_dataset.py` computes descriptive statistics and generates figures for the paper
- `/src/regressions_analysis.R` contains the regression models used in the analysis
- `/notebooks/` contains notebooks for finding book advertisements, LLM-based title extraction, and training evaluation
- `/prompts/` contains the LLM prompts used for title and author extraction
- `/data/training/` contains the manually annotated training data for the category classifier
- `/figs/` contains all figures generated for the paper


## Data & paper 📝

The extracted and classified dataset will be made available upon acceptance.


## Project Organization 🏗️

```
├── LICENSE                                     <- Open-source license.
│
├── README.md                                   <- The top-level README for developers using this project.
│
├── src/
│   │
│   ├── batching/
│   │   ├── 00_make_batches.py                  <- Prepare advertisement texts as LLM input batches.
│   │   ├── 01_submit_batches_auto.py           <- Submit batches to the LLM API.
│   │   ├── 02_check_download_batches.py        <- Check batch status and download completed results.
│   │   └── 03_parse_and_merge.py               <- Parse LLM output and merge with source data.
│   │
│   ├── cleaning/
│   │   ├── normalize_titles.py                 <- Normalize and deduplicate extracted titles.
│   │   ├── normalize_author_names.py           <- Normalize author name strings.
│   │   ├── author_name_clusters.py             <- Cluster variant author name spellings.
│   │   ├── match_abbreviated_authors.py        <- Match abbreviated author names to full forms.
│   │   ├── fill_author_from_dupe.py            <- Propagate author names across duplicate titles.
│   │   ├── fill_firstname_and_trust_author.py  <- Fill missing first names and validate author fields.
│   │   ├── extract_lastname_from_title.py      <- Extract last names embedded in title strings.
│   │   ├── apply_canonical_author.py           <- Apply canonical author name after clustering.
│   │   ├── autocheck_books.py                  <- Automated quality checks on book records.
│   │   ├── autocheck_frequent_authors.py       <- Flag potential errors in frequent author entries.
│   │   ├── autocheck_rare_titles.py            <- Flag potential errors in rare title entries.
│   │   ├── check_multi_author_titles.py        <- Detect and handle multi-author title strings.
│   │   ├── clean_title_prefix.py               <- Remove common noise prefixes from titles.
│   │   ├── flag_short_titles.py                <- Flag suspiciously short title strings for review.
│   │   └── list_long_titles_multi_author.py    <- List long titles with multiple author candidates.
│   │
│   ├── train_category_classifier.py            <- Train and evaluate the subject category classifier.
│   ├── analyze_dataset.py                      <- Descriptive statistics and figure generation.
│   ├── explore_data.py                         <- Exploratory data analysis utilities.
│   ├── create_map.py                           <- Generate the newspaper geography map figure.
│   ├── regressions_analysis.R                  <- Regression models for geographic and temporal analysis.
│   ├── create_sample_for_gold.py               <- Sample records for manual gold annotation.
│   ├── download_sheets.py                      <- Download annotated training sheets to local CSVs.
│   ├── push_to_hub.py                          <- Push the main dataset to HuggingFace Hub.
│   └── push_gold_to_hub.py                     <- Push the gold/predicted dataset to HuggingFace Hub.
│
├── notebooks/
│   ├── find_book_ads.ipynb                     <- Detect book advertisements from announcements dataset.
│   ├── get_announcements.ipynb                 <- Create subcorpus with announcements.
│   ├── get_titles_with_api.ipynb               <- Extract titles and authors via LLM API.
│   └── train_book_ads_classifier.ipynb         <- Train and evaluate the category classifier interactively.
│
├── prompts/                                    <- LLM prompt templates used for title/author extraction.
│
├── models/
│   └── category_classifier_gold_original.joblib  <- Trained TF-IDF logistic regression classifier.
│
├── data/
│   └── training/                               <- Manually annotated CSV files for classifier training.
│
└── figs/                                       <- Generated figures used in the paper.
```
