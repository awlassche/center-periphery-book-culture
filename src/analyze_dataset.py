# %% Imports & config
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.ticker as mticker
import seaborn as sns
from datasets import load_dataset

for _font_path in [
    "/Users/au711514/Library/Fonts/RobotoCondensed-Regular.ttf",
    "/Users/au711514/Library/Fonts/RobotoCondensed-Bold.ttf",
]:
    fm.fontManager.addfont(_font_path)
plt.rcParams["font.family"] = "Roboto Condensed"

CATEGORY_COLORS = {
    "Agriculture, household and practical arts": "#C2B748",
    "Almanacs and other light readings":      "#E9D758",
    "Education and Bildung":                  "#FAF2BA",
    "History, geography and philosophy":      "#297373",
    "Law, politics and public affairs":       "#4FA5A5",
    "Literature and personal writings":       "#B3DCDC",
    "Music":                                  "#CC6942",
    "Religion, theology and psalms":          "#FF8552",
    "Theatre":                                "#FFAA84",
    "Unknown":                                "#FFE1D6",
}

NEWSPAPER_META = {
    # prefix → (short label, full title, town, population)
    "aalborg1818": ("Aalborg",       "Aalborg Stiftstidende",                "Aalborg",     6500),
    "aalborg1827": ("Aalborg",       "Aalborg Stiftstidende",                "Aalborg",     6500),
    "aarhus":      ("Aarhus",        "Aarhuus Stifts-Tidende",               "Aarhus",     6000),
    "berlingske":  ("Copenhagen",    "Berlingske Tidende",                   "Copenhagen", 113000),
    "maribo":      ("Maribo",        "Lolland-Falsters Stifts-Tidende",       "Maribo",     1000),
    "odense":      ("Odense",        "Odense Adresse-Contoirs Efterretninger","Odense",    8000),
    "ribe":        ("Ribe",          "Ribe Stifts Adresseaviser",            "Ribe",       2300),
    "slagelse":    ("Slagelse",      "Den Vest-Sjællandske Avis",            "Slagelse",   2700),
    "thisted":     ("Thisted",       "Den Nord-Cimbriske Tilskuer",          "Thisted",    1600),
    "viborg":      ("Viborg",        "Viborger Samler",                      "Viborg",     3100),
}

COPENHAGEN = "Copenhagen"

HF_DATASET_ID = "awlassche/danish-book-ads"

# %% Load dataset from Hugging Face
df = load_dataset(HF_DATASET_ID, split="train").to_pandas()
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

# Top 20 titles overall (by ad count)
print("\nTop 20 titles (ad count):")
print(books["clean_title"].value_counts(dropna=True).head(20).to_string())

# Top 20 authors overall (by ad count)
print("\nTop 20 authors (ad count):")
print(books["full_name"].value_counts(dropna=True).head(20).to_string())

# Top 20 titles per category
print("\n--- Top 20 titles per category ---")
for cat, grp in books.groupby("category_predicted", dropna=True):
    top = grp["clean_title"].value_counts(dropna=True).head(20)
    print(f"\n{cat} ({len(grp):,} rows)")
    print(top.to_string())

# Top 20 authors per category
print("\n--- Top 20 authors per category ---")
for cat, grp in books.groupby("category_predicted", dropna=True):
    top = grp["full_name"].value_counts(dropna=True).head(20)
    print(f"\n{cat} ({len(grp):,} rows)")
    print(top.to_string())

# %% 0.1 Share of book ads among all ads per newspaper
ads_ds = load_dataset("awlassche/danish-newspaper-ads", split="train")
ads_df = ads_ds.to_pandas()

print("Columns:", ads_df.columns.tolist())
print(ads_df.head(3))

# %%
# Number of ads per newspaper between 1800 and 1850
ads_df["date"] = pd.to_datetime(ads_df["date"], errors="coerce")
ads_df = ads_df[(ads_df["date"].dt.year >= 1800) & (ads_df["date"].dt.year <= 1850)]
print("\nAd counts per newspaper:")
print(ads_df["newspaper"].value_counts().to_string())   

# Number of editions per newspaper (unique dates) between 1800 and 1850
print("\nEdition counts per newspaper:")
print(ads_df.groupby("newspaper")["date"].nunique().to_string())

# %% Stats on number of books advertised per newspaper, normalized by number of editions (as a proxy for newspaper size

# Combined newspaper summary table
_base = books.dropna(subset=["clean_title", "date"])

# Date range per newspaper prefix (used to split Aalborg into its two series)
_date_ranges = _base.groupby("newspaper")["date"].agg(["min", "max"])

# Total editions per prefix from ads_df, filtered to that prefix's observed date range
def _count_editions(prefix):
    full_title = NEWSPAPER_META.get(prefix, (None, "", "", 0))[1]
    lo, hi = _date_ranges.loc[prefix, ["min", "max"]]
    return ads_df.loc[
        (ads_df["newspaper"] == full_title) & ads_df["date"].between(lo, hi),
        "date"
    ].nunique()

n_editions = pd.Series(
    {p: _count_editions(p) for p in _date_ranges.index},
    name="n_editions"
)
n_editions.index.name = "newspaper"

# Unique author-title combos per newspaper prefix
n_unique = (
    _base.groupby("newspaper")
    .apply(lambda g: g.drop_duplicates(subset=["full_name", "clean_title"]).shape[0])
    .rename("n_unique_combos")
)

n_book_ads = _base.groupby("newspaper").size().rename("n_book_ads")

summary = pd.concat([n_unique, n_book_ads, n_editions], axis=1).reset_index()
summary["avg_combos_per_edition"] = summary["n_unique_combos"] / summary["n_editions"]
summary["label"] = summary["newspaper"].map(lambda x: NEWSPAPER_META.get(x, (x, x))[1])
summary = summary.sort_values("label")

print("\nNewspaper summary table:")
print(f"{'Newspaper':<45} {'Editions':>10} {'Book ads':>10} {'Unique combos':>15} {'Avg combos/ed':>15}")
print("-" * 97)
for _, row in summary.iterrows():
    print(f"{row['label']:<45} {int(row['n_editions']):>10,} {int(row['n_book_ads']):>10,} {int(row['n_unique_combos']):>15,} {row['avg_combos_per_edition']:>15.2f}")


# %%
# Add town column by matching on full newspaper title
full_to_town = {meta[1]: meta[2] for meta in NEWSPAPER_META.values()}
# For 'Aalborgs Stifts Adresseavis', make town 'Aalborg' explicitly since it doesn't match the full title in NEWSPAPER_META
full_to_town["Aalborgs Stifts Adresseavis"] = "Aalborg"
ads_df["town"] = ads_df["newspaper"].map(full_to_town)

# %%
# Count all ads per newspaper prefix (same prefix scheme as books["newspaper"])
all_ads = ads_df["town"].value_counts().rename("total_ads")

# Book ad counts per newspaper prefix
book_ads = books["town"].value_counts().rename("book_ads")

share_df = pd.concat([book_ads, all_ads], axis=1).dropna()
share_df["share"] = share_df["book_ads"] / share_df["total_ads"]
share_df["label"] = share_df.index.map(lambda x: NEWSPAPER_META.get(x, (x,))[0])
share_df = share_df.sort_values("share", ascending=True)

#print(share_df[["label", "book_ads", "total_ads", "share"]])

# Plot
fig, ax = plt.subplots(figsize=(6, 3))
bars = ax.barh(share_df["label"], share_df["share"] * 100,
               color="#CC6942") #, alpha=0.7)
ax.set_xlabel("Book advertisements as percentage of all Announcements")
for bar, (_, row) in zip(bars, share_df.iterrows()):
    ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
            f"{int(row['book_ads']):,} / {int(row['total_ads']):,}",
            va="center", fontsize=9, color="#555555")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig("../figs/book_ad_share_per_newspaper.pdf", bbox_inches="tight")
plt.show()

# %% 1. Horizontal bar plot of category sizes
cat_counts = books["category_predicted"].value_counts(dropna=True).sort_values()
colors = [CATEGORY_COLORS.get(c, "#aaaaaa") for c in cat_counts.index]

fig, ax = plt.subplots(figsize=(7, 4))

ax.barh(cat_counts.index, cat_counts.values, color=colors)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
ax.set_xlabel("Number of book titles")
#ax.set_title("Category sizes")
#ax.spines["top"].set_visible(False)
#ax.spines["right"].set_visible(False)
ax.grid(True, alpha=0.3)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig("../figs/category_sizes.pdf", bbox_inches="tight")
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

fig, ax = plt.subplots(figsize=(7, 6))
cross_norm.plot(kind="bar", stacked=True, color=bar_colors, ax=ax, legend=True, width=0.8)
ax.set_ylabel("Proportion of advertisements")
ax.set_xlabel("")
ax.set_xticklabels(cross_norm.index, rotation=0, ha="center")
#ax.set_title("Category distribution per newspaper (normalized)")
#ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
ax.legend(title="Category", loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
plt.tight_layout()
plt.savefig("../figs/category_distribution_per_newspaper.pdf", bbox_inches="tight") 
plt.show()

# %% 2b. Heatmap of KL divergences between newspaper category distributions
# KL(P || Q): row = P, column = Q  (non-symmetric)
from scipy.stats import entropy
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Add small epsilon so no zero-probability bins cause KL = inf
EPS = 1e-9
cross_smooth = cross_norm + EPS
cross_smooth = cross_smooth.div(cross_smooth.sum(axis=1), axis=0)

n = len(cross_smooth)
dist_matrix = pd.DataFrame(index=cross_smooth.index, columns=cross_smooth.index, dtype=float)
for a in cross_smooth.index:
    for b in cross_smooth.index:
        # entropy(pk, qk) = KL(pk || qk)
        dist_matrix.loc[a, b] = entropy(cross_smooth.loc[a], cross_smooth.loc[b])

# Define custom colormap from yellow to teal
custom_cmap = LinearSegmentedColormap.from_list("yellow_to_teal", ["white", "#FF8552"])

fig, ax = plt.subplots(figsize=(7, 5))
im = ax.imshow(dist_matrix.values.astype(float), cmap=custom_cmap, vmin=0)
ax.set_xticks(range(n))
ax.set_yticks(range(n))
ax.set_xticklabels(cross_smooth.index, rotation=45, ha="right", fontsize=9)
ax.set_yticklabels(cross_smooth.index, fontsize=9)
for i in range(n):
    for j in range(n):
        ax.text(j, i, f"{dist_matrix.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if dist_matrix.iloc[i, j] > 0.25 else "black")
plt.colorbar(im, ax=ax, label="Kullback-Leibler divergence")
#ax.set_title("KL divergence between newspaper category distributions")
plt.tight_layout()
plt.savefig("../figs/kl_divergence_heatmap.pdf", bbox_inches="tight")
plt.show()

# %% 2c. Category distribution per year, 3×3 stacked area grid
books["year"] = books["date"].dt.year

all_categories = list(CATEGORY_COLORS.keys())
towns = sorted(books["town"].dropna().unique())

NCOLS, NROWS = 3, 3
fig, axes = plt.subplots(NROWS, NCOLS, figsize=(11, 8), sharey=True, sharex=True)
axes_flat = axes.flatten()

legend_handles = None

for idx, (town, ax) in enumerate(zip(towns, axes_flat)):
    town_df = books[books["town"] == town].copy()

    yearly = (
        town_df.groupby(["year", "category_predicted"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=all_categories, fill_value=0)
    )
    yearly = yearly.loc[:, yearly.sum() > 0]

    if yearly.empty:
        ax.set_visible(False)
        continue

    yearly_norm = yearly.div(yearly.sum(axis=1), axis=0)
    bar_colors = [CATEGORY_COLORS.get(c, "#aaaaaa") for c in yearly_norm.columns]

    yearly_norm.plot(kind="area", stacked=True, color=bar_colors, ax=ax, legend=False, linewidth=0)

    ax.set_title(town, fontsize=13)
    ax.set_xlabel("")
    ax.set_ylabel("Share" if idx % NCOLS == 0 else "")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    #ax.set_xlim(yearly_norm.index.min(), yearly_norm.index.max())
    # Set xlim to 1800-1850 for all plots for better comparability
    ax.set_xlim(1800, 1850)
    ax.set_ylim(0, 1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if legend_handles is None:
        legend_handles = [
            plt.Rectangle((0, 0), 1, 1, color=CATEGORY_COLORS.get(c, "#aaaaaa"))
            for c in yearly_norm.columns
        ]
        legend_labels = list(yearly_norm.columns)

# Hide any unused subplots
for ax in axes_flat[len(towns):]:
    ax.set_visible(False)

fig.legend(
    legend_handles, legend_labels,
    title="Category",
    loc="lower center",
    bbox_to_anchor=(0.5, -0.05),
    ncol=4,
    fontsize=11,
    frameon=False,
)
plt.tight_layout(rect=[0, 0.08, 1, 1])
plt.savefig('../figs/norm_category_distribution_over_time_per_town_1800_1850.pdf', bbox_inches='tight')
plt.show()

# %% 2d. Same grid but absolute counts
NCOLS, NROWS = 3, 3
fig, axes = plt.subplots(NROWS, NCOLS, figsize=(11, 8), sharey=False, sharex=True)
axes_flat = axes.flatten()

legend_handles = None

for idx, (town, ax) in enumerate(zip(towns, axes_flat)):
    town_df = books[books["town"] == town].copy()

    yearly = (
        town_df.groupby(["year", "category_predicted"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=all_categories, fill_value=0)
    )
    yearly = yearly.loc[:, yearly.sum() > 0]

    if yearly.empty:
        ax.set_visible(False)
        continue

    bar_colors = [CATEGORY_COLORS.get(c, "#aaaaaa") for c in yearly.columns]

    yearly.plot(kind="area", stacked=True, color=bar_colors, ax=ax, legend=False, linewidth=0)

    ax.set_title(town, fontsize=13)
    ax.set_xlabel("")
    ax.set_ylabel("Advertisements" if idx % NCOLS == 0 else "")
    ax.set_xlim(1800, 1850)
    ax.set_ylim(0)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if legend_handles is None:
        legend_handles = [
            plt.Rectangle((0, 0), 1, 1, color=CATEGORY_COLORS.get(c, "#aaaaaa"))
            for c in yearly.columns
        ]
        legend_labels = list(yearly.columns)

for ax in axes_flat[len(towns):]:
    ax.set_visible(False)

fig.legend(
    legend_handles, legend_labels,
    title="Category",
    loc="lower center",
    bbox_to_anchor=(0.5, -0.05),
    ncol=4,
    fontsize=11,
    frameon=False,
)
plt.tight_layout(rect=[0, 0.08, 1, 1])
plt.savefig('../figs/abs_category_distribution_over_time_per_town_1800_1850.pdf', bbox_inches='tight')    
plt.show()

# %% 2f. Extensive vs. intensive reading — Lorenz curves & Gini heatmap
import numpy as np

def lorenz_curve(counts):
    """Return (x, y) for a Lorenz curve given a sequence of counts."""
    counts = np.sort(np.array(counts, dtype=float))
    cum = np.cumsum(counts)
    x = np.linspace(0, 1, len(counts) + 1)
    y = np.concatenate([[0], cum / cum[-1]])
    return x, y

def gini(counts):
    """Gini coefficient from a sequence of counts (0 = perfect equality)."""
    counts = np.sort(np.array(counts, dtype=float))
    n = len(counts)
    if n == 0 or counts.sum() == 0:
        return np.nan
    idx = np.arange(1, n + 1)
    return (2 * (idx * counts).sum() / (n * counts.sum())) - (n + 1) / n

# Ad counts per title, grouped by category
title_counts_by_cat = (
    books.dropna(subset=["clean_title"])
    .groupby(["category_predicted", "clean_title"])
    .size()
    .reset_index(name="n_ads")
)

# --- Lorenz curves per category ---
cats_ordered = [c for c in CATEGORY_COLORS if c in title_counts_by_cat["category_predicted"].unique()]

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot([0, 1], [0, 1], color="#aaaaaa", linewidth=1, linestyle="--", label="Perfect equality")

for cat in cats_ordered:
    counts = title_counts_by_cat.loc[title_counts_by_cat["category_predicted"] == cat, "n_ads"]
    x, y = lorenz_curve(counts)
    g = gini(counts)
    ax.plot(x, y, color=CATEGORY_COLORS[cat], linewidth=1.8, label=f"{cat}  (Gini={g:.2f})")

ax.set_xlabel("Cumulative share of titles (ranked by ad count)")
ax.set_ylabel("Cumulative share of advertisements")
ax.legend(title="Category", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8, frameon=False)
ax.grid(True, alpha=0.3)
#ax.spines["top"].set_visible(False)
#ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig("../figs/lorenz_curves_per_category.pdf", bbox_inches="tight")
plt.show()

# %% 2h. Gini heatmap: town × category

# --- Gini heatmap: town × category ---
title_counts_by_town_cat = (
    books.dropna(subset=["clean_title", "town"])
    .groupby(["town", "category_predicted", "clean_title"])
    .size()
    .reset_index(name="n_ads")
)

gini_matrix = (
    title_counts_by_town_cat
    .groupby(["town", "category_predicted"])["n_ads"]
    .apply(gini)
    .unstack("category_predicted")
    .reindex(columns=cats_ordered)
)
# Sort towns by overall Gini (mean across categories) descending
gini_matrix = gini_matrix.loc[gini_matrix.mean(axis=1).sort_values(ascending=False).index]

fig, ax = plt.subplots(figsize=(7, 4))
im = ax.imshow(gini_matrix.values.astype(float), cmap=custom_cmap, vmin=0, vmax=1, aspect="auto")

ax.set_xticks(range(len(gini_matrix.columns)))
ax.set_xticklabels(gini_matrix.columns, rotation=40, ha="right", fontsize=9)
ax.set_yticks(range(len(gini_matrix.index)))
ax.set_yticklabels(gini_matrix.index, fontsize=9)

for i in range(len(gini_matrix.index)):
    for j in range(len(gini_matrix.columns)):
        val = gini_matrix.iloc[i, j]
        if not np.isnan(val):
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if val > 0.6 else "black")

plt.colorbar(im, ax=ax, label="Gini coefficient  (0 = extensive, 1 = intensive)")
#ax.set_title("Concentration of advertisements by title — Gini coefficient (town × category)")
plt.tight_layout()
#plt.savefig("../figs/gini_heatmap_town_category.pdf", bbox_inches="tight")
plt.show()

# %% 2g. Scatter plot: advertising lifespan × frequency (burst vs. sustained)
# One point per (clean_title, category) — majority category wins if conflicted
scatter_base = books.dropna(subset=["clean_title", "date"]).copy()

title_stats = (
    scatter_base
    .groupby("clean_title")
    .agg(
        n_ads      = ("date", "count"),
        lifespan   = ("date", lambda x: (x.max() - x.min()).days),
        category   = ("category_predicted", lambda x: x.value_counts().index[0]),
    )
    .reset_index()
)

# Only titles with at least 2 ads (lifespan is undefined for single-ad titles)
title_stats = title_stats[title_stats["n_ads"] >= 2].copy()

fig, ax = plt.subplots(figsize=(9, 6))

for cat in cats_ordered:
    sub = title_stats[title_stats["category"] == cat]
    ax.scatter(
        sub["lifespan"], sub["n_ads"],
        color=CATEGORY_COLORS.get(cat, "#aaaaaa"),
        alpha=0.7, s=18, linewidths=0, label=cat,
    )

# Annotate the top-N most extreme titles (longest lifespan + most ads)
#TOP_LABEL = 8
#extremes = title_stats.nlargest(TOP_LABEL, "lifespan")
#for _, row in extremes.iterrows():
#    ax.annotate(
#        row["clean_title"],
#        (row["lifespan"], row["n_ads"]),
#        xytext=(4, 2), textcoords="offset points",
#        fontsize=6.5, color="#333333",
#    )

# Log scale on both axes to spread the long tail
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Advertising lifespan (days, log scale)")
ax.set_ylabel("Number of advertisements (log scale)")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Quadrant guide lines: median lifespan & median ad count
med_lifespan = title_stats["lifespan"].median()
med_ads      = title_stats["n_ads"].median()
ax.axvline(med_lifespan, color="#aaaaaa", linewidth=0.8, linestyle="--")
ax.axhline(med_ads,      color="#aaaaaa", linewidth=0.8, linestyle="--")

# Quadrant labels
xlim = ax.get_xlim()
ylim = ax.get_ylim()
ax.text(med_lifespan * 0.5, ylim[1] * 0.7,  "burst",             fontsize=8, color="#888888", ha="center")
ax.text(med_lifespan * 4,   ylim[1] * 0.7,  "sustained\nintensive", fontsize=8, color="#888888", ha="center")
ax.text(med_lifespan * 0.5, ylim[0] * 1.5,  "one-off",           fontsize=8, color="#888888", ha="center")
ax.text(med_lifespan * 4,   ylim[0] * 1.5,  "slow\nextensive",   fontsize=8, color="#888888", ha="center")

ax.legend(title="Category", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8, frameon=False)
plt.tight_layout()
#plt.savefig("../figs/scatter_lifespan_vs_frequency.pdf", bbox_inches="tight")
plt.show()

# %% 2h. Temporal Gini per category
# For each title, bin its ads by month and compute Gini over those monthly counts.
# Gini ≈ 1 → all ads fell in one month (burst); Gini ≈ 0 → evenly spread (sustained).
# Only titles with ads in at least 2 distinct months are included (single-month = trivially 1).

temporal_base = books.dropna(subset=["clean_title", "date"]).copy()
temporal_base["month"] = temporal_base["date"].dt.to_period("M")

def temporal_gini(grp):
    monthly_counts = grp.groupby("month").size().values
    if len(monthly_counts) < 2:
        return np.nan
    return gini(monthly_counts)

tgini_per_title = (
    temporal_base
    .groupby(["clean_title", "category_predicted"])
    .apply(temporal_gini, include_groups=False)
    .reset_index(name="temporal_gini")
    .dropna(subset=["temporal_gini"])
)

# Average temporal Gini per category with 95% bootstrap CI
rng = np.random.default_rng(42)

cat_tgini = []
for cat in cats_ordered:
    vals = tgini_per_title.loc[tgini_per_title["category_predicted"] == cat, "temporal_gini"].values
    if len(vals) == 0:
        continue
    mean = vals.mean()
    boots = [rng.choice(vals, len(vals), replace=True).mean() for _ in range(1000)]
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    cat_tgini.append({"category": cat, "mean": mean, "ci_lo": ci_lo, "ci_hi": ci_hi, "n": len(vals)})

cat_tgini_df = pd.DataFrame(cat_tgini).sort_values("mean", ascending=True)

fig, ax = plt.subplots(figsize=(7, 4))
colors = [CATEGORY_COLORS.get(c, "#aaaaaa") for c in cat_tgini_df["category"]]
bars = ax.barh(cat_tgini_df["category"], cat_tgini_df["mean"], color=colors)

# 95% CI whiskers
for _, row in cat_tgini_df.iterrows():
    y = list(cat_tgini_df["category"]).index(row["category"])
    ax.plot([row["ci_lo"], row["ci_hi"]], [y, y], color="#555555", linewidth=1.5)
    ax.plot([row["ci_lo"], row["ci_lo"]], [y - 0.15, y + 0.15], color="#555555", linewidth=1.5)
    ax.plot([row["ci_hi"], row["ci_hi"]], [y - 0.15, y + 0.15], color="#555555", linewidth=1.5)

# Annotate n — placed just after the right whisker (ci_hi + fixed offset)
ANNOT_OFFSET = 0.005
for bar, (_, row) in zip(bars, cat_tgini_df.iterrows()):
    ax.text(row["ci_hi"] + ANNOT_OFFSET, bar.get_y() + bar.get_height() / 2,
            f"n={row['n']:,}", va="center", fontsize=8, color="#555555")

ax.set_xlabel("Mean temporal Gini  (0 = sustained, 1 = burst)")
ax.set_xlim(0, 0.2)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig("../figs/temporal_gini_per_category.pdf", bbox_inches="tight")
plt.show()

# %% 2h-ii. Sensitivity check: temporal Gini binned by day instead of month
temporal_base["day"] = temporal_base["date"].dt.to_period("D")

def temporal_gini_day(grp):
    daily_counts = grp.groupby("day").size().values
    if len(daily_counts) < 2:
        return np.nan
    return gini(daily_counts)

tgini_day = (
    temporal_base
    .groupby(["clean_title", "category_predicted"])
    .apply(temporal_gini_day, include_groups=False)
    .reset_index(name="temporal_gini_day")
    .dropna(subset=["temporal_gini_day"])
)

# Merge monthly and daily results on the same titles
comparison = tgini_per_title.merge(tgini_day, on=["clean_title", "category_predicted"])

# Correlation between the two
corr = comparison[["temporal_gini", "temporal_gini_day"]].corr().iloc[0, 1]
print(f"Pearson correlation (monthly vs daily Gini): {corr:.4f}")

# Mean per category for both binnings
comp_cat = []
for cat in cats_ordered:
    sub = comparison[comparison["category_predicted"] == cat]
    if sub.empty:
        continue
    comp_cat.append({
        "category": cat,
        "monthly": sub["temporal_gini"].mean(),
        "daily":   sub["temporal_gini_day"].mean(),
    })
comp_cat_df = pd.DataFrame(comp_cat).sort_values("monthly", ascending=True)

# Side-by-side bar chart
x = np.arange(len(comp_cat_df))
width = 0.35
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(x - width/2, comp_cat_df["monthly"], width, label="Monthly bins",
        color=[CATEGORY_COLORS.get(c, "#aaaaaa") for c in comp_cat_df["category"]], alpha=0.9)
ax.barh(x + width/2, comp_cat_df["daily"],   width, label="Daily bins",
        color=[CATEGORY_COLORS.get(c, "#aaaaaa") for c in comp_cat_df["category"]], alpha=0.45)
ax.set_yticks(x)
ax.set_yticklabels(comp_cat_df["category"], fontsize=9)
ax.set_xlabel("Mean temporal Gini")
ax.legend(frameon=False)
ax.set_title(f"Monthly vs daily binning  (r = {corr:.3f})")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.show()

# %% 2i. Geographic reach: total ad count × number of towns per (author, title)
reach_base = books.dropna(subset=["clean_title", "town"]).copy()
reach_base["author_title"] = reach_base["full_name"].fillna("") + " | " + reach_base["clean_title"]

title_reach = (
    reach_base
    .groupby("author_title")
    .agg(
        n_ads    = ("author_title", "count"),
        n_towns  = ("town", "nunique"),
        category = ("category_predicted", lambda x: x.value_counts().index[0]),
        clean_title = ("clean_title", "first"),
    )
    .reset_index()
)

# Jitter n_towns (discrete 1–9) slightly so points don't pile on top of each other
rng_jitter = np.random.default_rng(0)
title_reach["jitter"] = rng_jitter.uniform(-0.25, 0.25, size=len(title_reach))

n_cols = 5
n_rows = 2
fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 6),
                         sharex=True, sharey=True)
axes_flat = axes.flatten()

# shared x limits across all subplots
x_max = title_reach["n_ads"].max() * 1.5

for i, cat in enumerate(cats_ordered):
    ax = axes_flat[i]
    sub = title_reach[title_reach["category"] == cat]
    ax.scatter(
        sub["n_ads"],
        sub["n_towns"] + sub["jitter"],
        color=CATEGORY_COLORS.get(cat, "#aaaaaa"),
        alpha=0.7, s=10, linewidths=0,
    )
    ax.set_title(cat, fontsize=9, wrap=True)
    ax.set_xscale("log")
    ax.set_xlim(0.8, x_max)
    ax.set_yticks(range(1, len(towns) + 1))
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# hide any unused subplots
for j in range(len(cats_ordered), len(axes_flat)):
    axes_flat[j].set_visible(False)

# shared axis labels
fig.supxlabel("Total number of advertisements (log scale)", fontsize=9, y=0.01)
fig.supylabel("Number of towns", fontsize=9, x=0.01)
plt.tight_layout()
plt.savefig("../figs/scatter_reach_vs_frequency.pdf", bbox_inches="tight")
plt.show()

# Quick summary print
print("Author–title combos by number of towns they appear in:")
print(title_reach["n_towns"].value_counts().sort_index().to_string())
print(f"\nAuthor–title combos in all {len(towns)} towns:")
print(title_reach[title_reach["n_towns"] == len(towns)][["author_title", "n_ads", "category"]].to_string(index=False))

# %% 2i-ii. Copenhagen vs periphery circulation overlap
# Restrict to 1824–1836 so all newspapers have comparable coverage periods
OVERLAP_START = "1824-01-01"
OVERLAP_END   = "1836-12-31"
reach_overlap = reach_base[
    reach_base["date"].between(OVERLAP_START, OVERLAP_END)
].copy()

title_towns = reach_overlap.groupby("author_title")["town"].apply(set)
non_cph_towns = sorted(t for t in reach_overlap["town"].dropna().unique() if t != COPENHAGEN)

cph_titles = set(title_towns[title_towns.apply(lambda t: COPENHAGEN in t)].index)

# 1. Of all author–title combos in the periphery, what % never appeared in Copenhagen?
periphery_titles = set(title_towns[title_towns.apply(lambda t: len(t - {COPENHAGEN}) > 0)].index)
periphery_never_cph = periphery_titles - cph_titles
pct_periphery_never_cph = len(periphery_never_cph) / len(periphery_titles) * 100

# 2. Of all author–title combos in Copenhagen, what % never appeared outside Copenhagen?
cph_only = set(title_towns[title_towns.apply(lambda t: t == {COPENHAGEN})].index)
pct_cph_only = len(cph_only) / len(cph_titles) * 100

print(f"Author–title combos in the periphery (any non-Cph town): {len(periphery_titles):,}")
print(f"  → never appeared in Copenhagen: {len(periphery_never_cph):,}  ({pct_periphery_never_cph:.1f}%)")
print(f"\nAuthor–title combos in Copenhagen: {len(cph_titles):,}")
print(f"  → never appeared outside Copenhagen: {len(cph_only):,}  ({pct_cph_only:.1f}%)")

# 3. Per individual town: % of that town's combos that never appeared in Copenhagen
print("\nPer town: share of author–title combos never advertised in Copenhagen")
print(f"{'Town':<15} {'Town combos':>12} {'Never in Cph':>14} {'%':>8}")
print("-" * 52)
for town in sorted(non_cph_towns):
    town_set = set(title_towns[title_towns.apply(lambda t: town in t)].index)
    never_cph = town_set - cph_titles
    pct = len(never_cph) / len(town_set) * 100 if town_set else 0
    print(f"{town:<15} {len(town_set):>12,} {len(never_cph):>14,} {pct:>7.1f}%")

# 4. Per individual town: % of Copenhagen's combos never advertised in that town
print("\nPer town: share of Copenhagen's author–title combos never advertised in that town")
print(f"{'Town':<15} {'Cph combos':>12} {'Never in town':>15} {'%':>8}")
print("-" * 52)
for town in sorted(non_cph_towns):
    town_set = set(title_towns[title_towns.apply(lambda t: town in t)].index)
    cph_never_in_town = cph_titles - town_set
    pct = len(cph_never_in_town) / len(cph_titles) * 100 if cph_titles else 0
    print(f"{town:<15} {len(cph_titles):>12,} {len(cph_never_in_town):>15,} {pct:>7.1f}%")

# %% 2j. Town-to-town overlap heatmap (asymmetric)
# Cell [row=A, col=B] = % of town A's unique author_title combos that also appear in town B

overlap_base = reach_overlap.dropna(subset=["clean_title", "town"]).copy()

town_sets = {
    town: set(overlap_base.loc[overlap_base["town"] == town, "author_title"])
    for town in sorted(overlap_base["town"].dropna().unique())
}

town_order = sorted(town_sets.keys())
overlap_matrix = pd.DataFrame(index=town_order, columns=town_order, dtype=float)
for town_a in town_order:
    for town_b in town_order:
        set_a = town_sets[town_a]
        overlap_matrix.loc[town_a, town_b] = (
            len(set_a & town_sets[town_b]) / len(set_a) * 100 if set_a else 0.0
        )

import copy

n_towns = len(town_order)

# NaN on diagonal → colormap renders it black; no annotation
disp = overlap_matrix.copy()
for t in town_order:
    disp.loc[t, t] = np.nan

cmap_diag = copy.copy(custom_cmap)
cmap_diag.set_bad("white")

annot_str = pd.DataFrame(
    [[f"{overlap_matrix.iloc[i, j]:.0f}%" if i != j else "" for j in range(n_towns)] for i in range(n_towns)],
    index=town_order, columns=town_order,
)

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(
    disp,
    ax=ax,
    cmap=cmap_diag,
    vmin=0, vmax=50,
    annot=annot_str,
    fmt="",
    annot_kws={"size": 12},
    linewidths=0.7,
    linecolor="white",
    cbar_kws={"label": "Share of Town A's titles also advertised in Town B (%)"},
)
ax.set_ylabel("Town A (advertising)")
ax.set_xlabel("Town B (overlapping)")
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="center", fontsize=12)
ax.set_yticklabels(ax.get_yticklabels(), fontsize=12, rotation=0)
for spine in ax.spines.values():
    spine.set_visible(False)
plt.tight_layout()
plt.savefig("../figs/town_overlap_heatmap.pdf", bbox_inches="tight")
plt.show()

# %% 3. Longevity: time between first and last advertisement

# Group by title plus author and category
grouped = books.groupby(['clean_title', 'full_name', 'category_predicted'])

# Calculate lifespan and ad count per book
book_stats = grouped['date'].agg(['min', 'max', 'count']).reset_index()
book_stats['lifespan'] = (book_stats['max'] - book_stats['min']).dt.days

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
palette = {cat: CATEGORY_COLORS.get(cat, "#aaaaaa") for cat in order}

plt.figure(figsize=(6, 4))
sns.boxplot(
    data=book_stats_nonzero,
    y="category_predicted",
    x="lifespan",
    order=order,
    orient="h",
    palette=palette,
    saturation=1,
    fliersize=3,
    linewidth=1,
)

plt.xscale("log")
plt.xlabel("Book advertising span")
plt.ylabel("")

ax = plt.gca()

# Explicit tick positions (days) with readable year/month labels
tick_days   = [1, 10, 30, 100, 365, 1000, 365*5, 365*10, 365*20, 365*50]
tick_labels = ["1 day", "10 days","1 month", "100 days", "1 year", "1000 days", "5 years", "10 years", "20 years", "50 years"]
ax.set_xticks(tick_days)
ax.set_xticklabels(tick_labels, rotation=45, ha="center", fontsize=8)
ax.xaxis.set_minor_locator(mticker.NullLocator())   # suppress minor ticks

sns.despine(left=True, bottom=True)
plt.tight_layout()
plt.savefig('../figs/boxplot_lifespan_books.pdf', bbox_inches='tight')
plt.show()

# %%

# Number of authors that appear once
author_counts = books["full_name"].value_counts()
single_appearance_authors = (author_counts == 1).sum()
print(f"Number of authors that appear only once: {single_appearance_authors:,}")

# Number of authors that appear more than once
multiple_appearance_authors = (author_counts > 1).sum()
print(f"Number of authors that appear more than once: {multiple_appearance_authors:,}")

# Number of author-book combinations that appear only once / more than once
combo_counts = books.dropna(subset=["clean_title"]).groupby(["full_name", "clean_title"], dropna=False).size()
single_appearance_combos   = (combo_counts == 1).sum()
multiple_appearance_combos = (combo_counts  > 1).sum()
print(f"Number of author-book combinations that appear only once: {single_appearance_combos:,}")
print(f"Number of author-book combinations that appear more than once: {multiple_appearance_combos:,}")      

# Distribution of ad counts per author-book combo
print("\nDistribution of ad counts per author-book combo:")
print(combo_counts.value_counts().sort_index().to_string())

# Distribution of ad counts per author
print("\nDistribution of ad counts per author:")
print(author_counts.value_counts().sort_index().to_string())    

# %%
# Percentage of books in each category, excluding the Unknown and Untagged category. So the remaining categories should sum up to 100%. 

category_counts = books["category_predicted"].value_counts(dropna=True)
known_counts = category_counts.drop(labels=["Unknown", "Untagged"], errors="ignore")
category_percentages = (known_counts / known_counts.sum() * 100).round(1)
print("Percentage of books in each category (excluding Unknown/Untagged):")
print(category_percentages.to_string())

# %%
