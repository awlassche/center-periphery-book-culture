# %% Imports & config
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.ticker as mticker
import seaborn as sns
import gspread
from google.oauth2.service_account import Credentials

for _font_path in [
    "/Users/au711514/Library/Fonts/RobotoCondensed-Regular.ttf",
    "/Users/au711514/Library/Fonts/RobotoCondensed-Bold.ttf",
]:
    fm.fontManager.addfont(_font_path)
plt.rcParams["font.family"] = "Roboto Condensed"

CATEGORY_COLORS = {
    "Agriculture, household and artisanship": "#C2B748",
    "Almanacs and other light readings":      "#E9D758",
    "Education and Bildung":                  "#FAF2BA",
    "History, philosophy and biographies":    "#297373",
    "Law, politics and government":           "#4FA5A5",
    "Literature and personal writings":       "#B3DCDC",
    "Music":                                  "#CC6942",
    "Religion, theology and psalms":          "#FF8552",
    "Theatre":                                "#FFAA84",
    "Untagged":                                "#FFE1D6",
    "Unknown":                                 "#CCCCCC"
}

NEWSPAPER_META = {
    # prefix → (short label, full title, town, population)
    "aalborg1818": ("Aalborg",       "Aalborg Stiftstidende",                "Aalborg",     6500),
    "aalborg1827": ("Aalborg",       "Aalborg Stiftstidende",                "Aalborg",     6500),
    "aarhus":      ("Aarhus",        "Aarhuus Stifts-Tidende",               "Aarhus",     6000),
    "berlingske":  ("Copenhagen",    "Berlingske Tidende",                   "Copenhagen", 113000),
    "maribo":      ("Maribo",        "Lolland-Falster Stifts-Tidende",       "Maribo",     1000),
    "odense":      ("Odense",        "Odense Adresse-Contoirs Efterretninger","Odense",    8000),
    "ribe":        ("Ribe",          "Ribe Stifts Adresseaviser",            "Ribe",       2300),
    "slagelse":    ("Slagelse",      "Den Vest-Sjællandske Avis",            "Slagelse",   2700),
    "thisted":     ("Thisted",       "Den Nord-Cimbriske Tilskuer",          "Thisted",    1600),
    "viborg":      ("Viborg",        "Viborger Samler",                      "Viborg",     3100),
}

CREDENTIALS_FILE = "../../credentials.json"
SPREADSHEET_ID   = "1f_uY1KrAxTghfCwcw6eilDmUufqlggsUyDJIcQYDtvM"
SHEET_NAME       = "books_only_with_split_author_names"

# %% Load sheet
scopes = ["https://www.googleapis.com/auth/spreadsheets"]
creds  = Credentials.from_service_account_file(CREDENTIALS_FILE, scopes=scopes)
gc     = gspread.authorize(creds)

ws  = gc.open_by_key(SPREADSHEET_ID).worksheet(SHEET_NAME)
raw = ws.get_all_values()

df = pd.DataFrame(raw[1:], columns=raw[0])
df = df.apply(lambda col: col.str.strip() if col.dtype == object else col)
df.replace("", pd.NA, inplace=True)

print(f"Loaded {len(df):,} rows × {len(df.columns)} columns")
print(df.columns.tolist())

# %% 0. Basic stats
books = df[df["category_predicted"].notna() & ~df["category_predicted"].eq("Subscription journals")].copy()
books["date"]      = pd.to_datetime(books["date"], errors="coerce")
books["newspaper"]      = books["id"].str.split("_").str[0]
books["newspaper_label"] = books["newspaper"].map(lambda x: NEWSPAPER_META.get(x, (x,))[0])
books["newspaper_full"]  = books["newspaper"].map(lambda x: NEWSPAPER_META.get(x, (x, x))[1])
books["town"]            = books["newspaper"].map(lambda x: NEWSPAPER_META.get(x, (None, None, x))[2])

# Replace Unknown category with 'Untagged' for better visualization
books["category_predicted"] = books["category_predicted"].replace("Unknown", "Untagged")

books[["date", "town", "category_predicted"]].to_csv("../data/books_for_r.csv", index=False)

n_rows          = len(books)
n_unique_titles = books["clean_title"].nunique(dropna=True)
n_unique_combos = books.dropna(subset=["clean_title"]).drop_duplicates(subset=["full_name", "clean_title"]).shape[0]
n_authors       = books["full_name"].nunique(dropna=True)

print(f"Total ad rows (predicted):         {n_rows:,}")
print(f"Unique clean_titles:               {n_unique_titles:,}")
print(f"Unique (author + title) combos:    {n_unique_combos:,}")
print(f"Unique authors (full_name):        {n_authors:,}")

# Top 10 titles overall (by ad count)
print("\nTop 10 titles (ad count):")
print(books["clean_title"].value_counts(dropna=True).head(10).to_string())

# Top 10 authors overall (by ad count)
print("\nTop 10 authors (ad count):")
print(books["full_name"].value_counts(dropna=True).head(10).to_string())

# Top 10 titles per category
print("\n--- Top 10 titles per category ---")
for cat, grp in books.groupby("category_predicted", dropna=True):
    top = grp["clean_title"].value_counts(dropna=True).head(10)
    print(f"\n{cat} ({len(grp):,} rows)")
    print(top.to_string())

# Top 10 authors per category
print("\n--- Top 10 authors per category ---")
for cat, grp in books.groupby("category_predicted", dropna=True):
    top = grp["full_name"].value_counts(dropna=True).head(10)
    print(f"\n{cat} ({len(grp):,} rows)")
    print(top.to_string())

# %% 1. Horizontal bar plot of category sizes
cat_counts = books["category_predicted"].value_counts(dropna=True).sort_values()
colors = [CATEGORY_COLORS.get(c, "#aaaaaa") for c in cat_counts.index]

fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(cat_counts.index, cat_counts.values, color=colors)
ax.set_xlabel("Number of book titles")
ax.set_title("Category sizes")
plt.tight_layout()
plt.show()

# %% 2. Normalized category distribution per newspaper (stacked bar)
# Newspaper derived from the first part of the id column (e.g. 'odense_1803-12-02_...' → 'odense')
MIN_ADS = 200
newspaper_counts = books["newspaper_label"].value_counts()
top_newspapers   = newspaper_counts[newspaper_counts >= MIN_ADS].index

sender_df = books[books["newspaper_label"].isin(top_newspapers)].copy()
cross = (
    sender_df.groupby(["newspaper_label", "category_predicted"])
    .size()
    .unstack(fill_value=0)
)
cross_norm = cross.div(cross.sum(axis=1), axis=0)
cross_norm = cross_norm.loc[newspaper_counts[top_newspapers].sort_values(ascending=False).index]

bar_colors = [CATEGORY_COLORS.get(c, "#aaaaaa") for c in cross_norm.columns]

fig, ax = plt.subplots(figsize=(9, 6))
cross_norm.plot(kind="bar", stacked=True, color=bar_colors, ax=ax, legend=True)
ax.set_ylabel("Proportion of advertisements")
ax.set_xlabel("")
ax.set_xticklabels(cross_norm.index, rotation=0, ha="center")
ax.set_title("Category distribution per newspaper (normalized)")
#ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
ax.legend(title="Category", loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)
plt.tight_layout()
plt.show()

# %% 2b. Heatmap of Jensen-Shannon distances between newspaper category distributions
from scipy.spatial.distance import jensenshannon
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Use the same cross_norm from above (newspapers × categories)
n = len(cross_norm)
dist_matrix = pd.DataFrame(index=cross_norm.index, columns=cross_norm.index, dtype=float)
for a in cross_norm.index:
    for b in cross_norm.index:
        dist_matrix.loc[a, b] = jensenshannon(cross_norm.loc[a], cross_norm.loc[b])

# Define custom colormap from yellow to teal
custom_cmap = LinearSegmentedColormap.from_list("yellow_to_teal", ["#FFE1D6", "#CC6942"])

fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(dist_matrix.values.astype(float), cmap=custom_cmap, vmin=0)
ax.set_xticks(range(n))
ax.set_yticks(range(n))
ax.set_xticklabels(cross_norm.index, rotation=45, ha="right", fontsize=9)
ax.set_yticklabels(cross_norm.index, fontsize=9)
for i in range(n):
    for j in range(n):
        ax.text(j, i, f"{dist_matrix.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if dist_matrix.iloc[i, j] > 0.25 else "black")
plt.colorbar(im, ax=ax, label="Jensen-Shannon distance")
ax.set_title("Distance between newspaper category distributions")
plt.tight_layout()
plt.show()

# %% 3. Longevity: time between first and last advertisement
books_dated = books.dropna(subset=["clean_title", "date"]).copy()

# Per title
title_longevity = (
    books_dated.groupby("clean_title")["date"]
    .agg(first="min", last="max")
)
title_longevity["days"] = (title_longevity["last"] - title_longevity["first"]).dt.days
title_longevity = title_longevity[title_longevity["days"] > 0]

print("Top 20 titles by longevity (days between first and last ad):")
print(title_longevity.sort_values("days", ascending=False).head(20)[["first", "last", "days"]].to_string())

# Per author
author_longevity = (
    books_dated.dropna(subset=["full_name"])
    .groupby("full_name")["date"]
    .agg(first="min", last="max")
)
author_longevity["days"] = (author_longevity["last"] - author_longevity["first"]).dt.days
author_longevity = author_longevity[author_longevity["days"] > 0]

print("\nTop 20 authors by longevity (days between first and last ad):")
print(author_longevity.sort_values("days", ascending=False).head(20)[["first", "last", "days"]].to_string())

# Plot: top 20 titles by longevity as horizontal range bars
top_titles = title_longevity.sort_values("days", ascending=False).head(20).sort_values("first")
fig, ax = plt.subplots(figsize=(10, 7))
for i, (title, row) in enumerate(top_titles.iterrows()):
    ax.plot([row["first"], row["last"]], [i, i], color=CATEGORY_COLORS["History, philosophy and biographies"], linewidth=3)
    ax.scatter([row["first"], row["last"]], [i, i], color=CATEGORY_COLORS["Music"], s=30, zorder=3)
ax.set_yticks(range(len(top_titles)))
ax.set_yticklabels([t[:50] for t in top_titles.index], fontsize=8)
ax.set_xlabel("Date")
ax.set_title("Top 20 titles by longevity")
plt.tight_layout()
plt.show()

# Plot: top 20 authors by longevity
top_authors = author_longevity.sort_values("days", ascending=False).head(20).sort_values("first")
fig, ax = plt.subplots(figsize=(10, 7))
for i, (author, row) in enumerate(top_authors.iterrows()):
    ax.plot([row["first"], row["last"]], [i, i], color=CATEGORY_COLORS["History, philosophy and biographies"], linewidth=3)
    ax.scatter([row["first"], row["last"]], [i, i], color=CATEGORY_COLORS["Music"], s=30, zorder=3)
ax.set_yticks(range(len(top_authors)))
ax.set_yticklabels([a[:50] for a in top_authors.index], fontsize=8)
ax.set_xlabel("Date")
ax.set_title("Top 20 authors by longevity")
plt.tight_layout()
plt.show()

# %%
# Group by title and category
grouped = books.groupby(['clean_title', 'category_predicted'])

# Calculate lifespan and ad count per book
book_stats = grouped['date'].agg(['min', 'max', 'count']).reset_index()
book_stats['lifespan'] = (book_stats['max'] - book_stats['min']).dt.days

# Average per category
category_stats = book_stats.groupby('category_predicted').agg(
    avg_lifespan=('lifespan', 'mean'),
    avg_ads=('count', 'mean')
).reset_index()

# Sort categories for clear plot
category_stats = category_stats.sort_values(by='category_predicted', ascending=False).reset_index(drop=True)

# Plot
fig, ax = plt.subplots(figsize=(6, 3))

for i, row in category_stats.iterrows():
    y = i
    ax.hlines(y, 0, row['avg_lifespan'], color='#297373', linewidth=2, linestyles='solid', alpha=0.8)
    ax.plot(0, y, 'o', color='#297373')  # Start at 0
    ax.plot(row['avg_lifespan'], y, 'o', color='#297373', alpha=0.7)  # End at lifespan
    ax.text(row['avg_lifespan'] + 15, y, f" {row['avg_ads']:.1f} ads", va='center', fontsize=9)

# Labels and formatting
ax.set_yticks(range(len(category_stats)))
ax.set_yticklabels(category_stats['category_predicted'])
ax.set_xlabel("Book advertising span in days")
#ax.set_title("Average Book Lifespan per Category\n(Green = first appearance, Red = last)")
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_visible(False)
ax.tick_params(left=False)
ax.tick_params(bottom=False)
ax.spines['bottom'].set_visible(False)
plt.tight_layout()
#plt.savefig('../figures/lifespan_books.pdf', bbox_inches='tight')
plt.show()

# %% Ad density per newspaper (book ads / total articles from HuggingFace dataset)
from datasets import load_dataset

# Load the full dataset – streaming avoids downloading all embeddings upfront
hf_ds = load_dataset("chcaa/eno-embs-old-news", split="train", streaming=True)

# Inspect the first example to find the newspaper identifier field
first = next(iter(hf_ds))
print("HuggingFace dataset fields:", list(first.keys()))
print("Example row:", {k: v for k, v in first.items() if k != "embedding"})

# %%
# Count total articles per newspaper in the HuggingFace dataset.
# Adjust `newspaper_field` below if the field name is different from what was printed above.
newspaper_field = "newspaper"   # ← change if needed based on output above

from collections import Counter

total_counts = Counter()
for row in load_dataset("chcaa/eno-embs-old-news", split="train", streaming=True):
    total_counts[row[newspaper_field]] += 1

print(f"Found {len(total_counts)} distinct newspaper values in HF dataset")
print(dict(list(total_counts.most_common(20))))

# %%
# Build density plot.
# The newspaper prefixes in your sheet (e.g. 'aalborg1818') may differ from
# the HF dataset keys – NEWSPAPER_META maps prefix → short label.
# We count book ads by newspaper prefix, then map both sides to a common key.

# Book ad counts per newspaper prefix
ad_counts = books["newspaper"].value_counts().rename("book_ads")

# Total article counts from HF (already collected above)
hf_total = pd.Series(total_counts, name="total_articles")

# Manual mapping: HF newspaper key → newspaper prefix used in your sheet.
# Inspect the printed output above and fill this dict if the keys differ.
HF_TO_PREFIX = {
    # "hf_key": "sheet_prefix",   # add entries as needed
    # e.g. "aalborg_stiftstidende": "aalborg1818",
}

# If no mapping needed (keys already match), skip the rename
if HF_TO_PREFIX:
    hf_total = hf_total.rename(index=HF_TO_PREFIX)

density_df = pd.concat([ad_counts, hf_total], axis=1).dropna()
density_df["density"] = density_df["book_ads"] / density_df["total_articles"]
density_df["label"] = density_df.index.map(lambda x: NEWSPAPER_META.get(x, (x,))[0])
density_df = density_df.sort_values("density", ascending=True)

print(density_df[["label", "book_ads", "total_articles", "density"]])

# Plot
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.barh(density_df["label"], density_df["density"] * 100,
               color=CATEGORY_COLORS["History, philosophy and biographies"])
ax.set_xlabel("Book ads as % of all articles")
ax.set_title("Book advertisement density per newspaper")
for bar, (_, row) in zip(bars, density_df.iterrows()):
    ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
            f"{int(row['book_ads'])} / {int(row['total_articles']):,}",
            va="center", fontsize=8, color="#555555")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig("../figures/ad_density_per_newspaper.pdf", bbox_inches="tight")
plt.show()

# %%
# Boxplots

# Exclude zero-day lifespans
book_stats_nonzero = book_stats[book_stats['lifespan'] > 0]

# Sort categories by name or by median lifespan if you prefer
order = (
    book_stats_nonzero.groupby('category_predicted')['lifespan']
    .median()
    .sort_values(ascending=False)
    .index
)

# Average ads per book per category
avg_ads = (
    book_stats_nonzero.groupby("category_predicted")["count"]
    .mean()
    .round(1)
)

# Share of 0-day lifespans per category
zero_share = (
    book_stats.groupby("category_predicted")["lifespan"]
    .apply(lambda x: (x == 0).mean() * 100)
    .round(1)
)

# --- Plot ---
plt.figure(figsize=(6, 4))
sns.boxplot(
    data=book_stats_nonzero,
    y="category_predicted",       # categories stacked vertically
    x="lifespan",       # lifespan on horizontal axis
    order=order,        # order categories by median lifespan
    #showfliers=False,
    orient="h",
    color="#297373",    # same color as before
    fliersize=3,        # show outliers
    linewidth=1
)

plt.xlabel("Book advertising span in years")
plt.ylabel("")  # category names on y-axis
#plt.title("Distribution of Book Lifespans per Category") # Books with 1 ad are excluded here - re-advertised books only

# Convert x axis ticks from days → years
ax = plt.gca()
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/365)}"))
ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

sns.despine(left=True, bottom=True)
#plt.tight_layout()
#plt.savefig('../figures/boxplot_lifespan_books.pdf', bbox_inches='tight')
plt.show()
# %%
