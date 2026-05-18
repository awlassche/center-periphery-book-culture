# %% Imports
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedGroupKFold, cross_val_predict, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# Register Roboto Condensed with matplotlib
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
    "History, geography and philosophy":     "#297373",                        #"#1E5252",
    "Law, politics and public affairs":           "#4FA5A5",
    "Literature and personal writings":       "#B3DCDC",
    "Music":                                  "#CC6942",
    "Religion, theology and psalms":          "#FF8552",
    #"Subscription journals":                  
    "Theatre":                                '#FFAA84',
    "Unknown":                                "#FFE1D6",
}

CREDENTIALS_FILE        = "../../credentials.json"
TRAINING_SPREADSHEET_ID = "1igymklPp-oZaOSsBC8Dog7P5xTsqYkgGL0Z3GK0bx2U"
TRAINING_SHEET_1        = "without_duplicates"
TRAINING_SHEET_2        = "theatre_music_poems"
TRAINING_SHEET_3        = "extra_gold"
TRAINING_SHEET_4        = "random_sample_confidence_check"

VALID_CATEGORIES = {
    "Agriculture, household and artisanship",
    "Almanacs and other light readings",
    "Education and Bildung",
    #"Geography, topography and biology",
    "History, philosophy and biographies",
    "Law, politics and government",
    "Literature and personal writings",
    "Religion, theology and psalms",
    #"Subscription journals",
    #"Theatre, music and poems",
    #"Unknown",
    "Theatre",
    "Music",
    "Poetry",
    "Geography",
    "Medicinal Sciences",
    "Physics",
    "Astronomy",
    "Chemistry",
    "Mathematics",
    "Biology",
}

# %% Load training data
from google.oauth2.service_account import Credentials
import gspread

def sheet_to_df(gc, spreadsheet_id, sheet_name):
    ws  = gc.open_by_key(spreadsheet_id).worksheet(sheet_name)
    raw = ws.get_all_values()
    # Deduplicate column names in case the sheet has repeated headers
    seen = {}
    cols = []
    for c in raw[0]:
        if c in seen:
            seen[c] += 1
            cols.append(f"{c}.{seen[c]}")
        else:
            seen[c] = 0
            cols.append(c)
    d   = pd.DataFrame(raw[1:], columns=cols)
    d   = d.apply(lambda col: col.str.strip() if col.dtype == object else col)
    d.replace("", pd.NA, inplace=True)
    print(f"  '{sheet_name}': {len(d):,} rows, columns: {list(d.columns)}")
    return d

scopes = ["https://www.googleapis.com/auth/spreadsheets"]
creds  = Credentials.from_service_account_file(CREDENTIALS_FILE, scopes=scopes)
gc     = gspread.authorize(creds)

df = pd.concat([
    sheet_to_df(gc, TRAINING_SPREADSHEET_ID, TRAINING_SHEET_1),
    sheet_to_df(gc, TRAINING_SPREADSHEET_ID, TRAINING_SHEET_2),
    sheet_to_df(gc, TRAINING_SPREADSHEET_ID, TRAINING_SHEET_3),
], ignore_index=True)

# %% (Optional) Add TRAINING_SHEET_4: gold-checked confidence sample
# 'correct'==TRUE  → use category_predicted
# 'correct'==FALSE → use category_correct
# 'correct'==empty → skip
sheet4_raw = sheet_to_df(gc, TRAINING_SPREADSHEET_ID, TRAINING_SHEET_4)
sheet4_raw["correct_upper"] = sheet4_raw["correct"].fillna("").str.strip().str.upper()
sheet4_true  = sheet4_raw[sheet4_raw["correct_upper"] == "TRUE"].copy()
sheet4_true["category"] = sheet4_true["category_predicted"]
sheet4_false = sheet4_raw[sheet4_raw["correct_upper"] == "FALSE"].copy()
sheet4_false["category"] = sheet4_false["category_correct"]
sheet4 = pd.concat([sheet4_true, sheet4_false], ignore_index=True)
sheet4 = sheet4.drop(columns=["correct_upper"], errors="ignore")
print(f"  Sheet4 adds {len(sheet4):,} rows ({len(sheet4_true):,} TRUE, {len(sheet4_false):,} FALSE)")
df = pd.concat([df, sheet4], ignore_index=True)
# %%

df = df[df["category"].isin(VALID_CATEGORIES)].copy()
df = df[df["cluster_label"].notna()].copy()
df["cluster_label"] = df["cluster_label"].str.strip()

# Strip honorific prefixes from author names
import re
HONORIFICS = ["Dr.", "Prof.", "Hr.", "Fru.", "Mag.", "Cand."]
_HONORIFIC_RE = re.compile(
    r"^(?:" + "|".join(re.escape(h) for h in HONORIFICS) + r")\s+",
    re.IGNORECASE,
)
df["author"] = df["author"].str.replace(_HONORIFIC_RE, "", regex=True)

# Merge Poetry category with 'Literature and personal writings'
df["category"] = df["category"].replace({"Poetry": "Literature and personal writings"})

# Create one category for Geography, Medicinal Sciences, Physics, Astronomy, Chemistry, Mathematics
df["category"] = df["category"].replace({
    "Geography": "History, geography and philosophy",
    "Medicinal Sciences": "Agriculture, household and practical arts",
    "Physics": "Education and Bildung", # or History etc, or Education etc
    "Astronomy": "Education and Bildung", # or History etc or Education etc
    "Chemistry": "Education and Bildung", # or History etc or Education etc
    "Mathematics": "Education and Bildung", # or History etc or Education etc
    "Biology": "Education and Bildung", # or History etc or Education etc
    "Agriculture, household and artisanship": "Agriculture, household and practical arts",  
    "History, philosophy and biographies": "History, geography and philosophy",
    "Law, politics and government": "Law, politics and public affairs"

})

# Cap each category at 200 samples
# df = df.groupby("category", group_keys=False).apply(
    # lambda g: g.sample(min(len(g), 200), random_state=42)
# )

print(f"Training rows: {len(df):,}")
print()
print(df["category"].value_counts().to_string())

# %% Fit TF-IDF + Logistic Regression, evaluate with 5-fold cross-validation
from sklearn.pipeline import Pipeline

y      = df["category"]
groups = df["cluster_label"].fillna("__unknown__")
cv     = StratifiedGroupKFold(n_splits=5)

def make_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            sublinear_tf=True,
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=5.0,
            solver="lbfgs",
            multi_class="multinomial",
        )),
    ])

# Experiment A: title only
X_title = df["cluster_label"]
pipe_title = make_pipeline()
y_pred_title = cross_val_predict(pipe_title, X_title, y, cv=cv, groups=groups)

print("=== Experiment A: title only ===\n")
print(classification_report(y, y_pred_title))

# Experiment B: title + author combined
df["title_and_author"] = df["cluster_label"].fillna("") + " | " + df["author"].fillna("")
X_both = df["title_and_author"]
pipe_both = make_pipeline()
y_pred_both = cross_val_predict(pipe_both, X_both, y, cv=cv, groups=groups)

print("=== Experiment B: title + author ===\n")
print(classification_report(y, y_pred_both))

# Pick the better model for everything below
from sklearn.metrics import accuracy_score
acc_title = accuracy_score(y, y_pred_title)
acc_both  = accuracy_score(y, y_pred_both)
print(f"Accuracy — title only: {acc_title:.3f}   title+author: {acc_both:.3f}")

if acc_both >= acc_title:
    print("→ Using title+author model\n")
    X, y_pred_cv, vectorizer = X_both, y_pred_both, pipe_both.named_steps["tfidf"]
    clf = pipe_both.named_steps["clf"]
else:
    print("→ Using title-only model\n")
    X, y_pred_cv, vectorizer = X_title, y_pred_title, pipe_title.named_steps["tfidf"]
    clf = pipe_title.named_steps["clf"]

# %% Confusion matrix
labels = sorted(y.unique())
cm = confusion_matrix(y, y_pred_cv, labels=labels)
cm_df = pd.DataFrame(cm, index=labels, columns=labels)

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(
    cm_df,
    annot=True,
    fmt="d",
    cmap="Blues",
    ax=ax,
    linewidths=0.5,
)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion matrix (5-fold CV)")
plt.tight_layout()
plt.show()

# %% Learning curve: F1 per category as training size grows
from sklearn.metrics import f1_score

categories = sorted(y.unique())
fractions  = np.linspace(0.1, 1.0, 10)
X_lc = df["title_and_author"]
g_lc = df["cluster_label"].fillna("__unknown__")

records = []
for frac in fractions:
    df_sub = df.sample(int(len(df) * frac), random_state=42)
    X_sub  = df_sub["title_and_author"]
    y_sub  = df_sub["category"]
    g_sub  = df_sub["cluster_label"].fillna("__unknown__")

    y_pred = cross_val_predict(
        make_pipeline(), X_sub, y_sub,
        cv=StratifiedGroupKFold(n_splits=5), groups=g_sub,
    )
    f1_per_cat = f1_score(y_sub, y_pred, labels=categories, average=None, zero_division=0)
    for cat, f1 in zip(categories, f1_per_cat):
        n_cat = (y_sub == cat).sum()
        if n_cat == 0:
            continue
        records.append({"n_category": n_cat, "category": cat, "f1": f1})

lc_df = pd.DataFrame(records)

fig, ax = plt.subplots(figsize=(7, 3.5))
for cat, grp in lc_df.groupby("category"):
    ax.plot(grp["n_category"], grp["f1"], marker="o", label=cat, color=CATEGORY_COLORS.get(cat, "#999999"))

ax.set_xlabel("Training samples for this category")
ax.set_ylabel("F1 score")
#ax.set_title("Learning curve — F1 per category (5-fold StratifiedGroupKFold)")
ax.legend(title='Category', bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8, frameon=False)
ax.set_ylim(0, 1)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("../figs/learning_curve_f1_by_category_gold_original.pdf", bbox_inches="tight")
plt.show()

# %% Misclassified examples — inspect where the model goes wrong for the categories 'History, philosophy and biographies' and 'Law, politics and government'
df = df.copy()
df["predicted"] = y_pred_cv
INSPECT_CATEGORIES = {"History, philosophy and biographies", "Law, politics and government"}

misclassified = df[
    (df["category"] != df["predicted"]) &
    (df["category"].isin(INSPECT_CATEGORIES))
][["cluster_label", "author", "category", "predicted"]]
print(f"Misclassified: {len(misclassified):,} / {len(df):,}  ({len(misclassified)/len(df)*100:.1f}%)\n")
for category, group in misclassified.groupby("category"):
    sample = group.sample(min(20, len(group)), random_state=1)
    print(f"-- {category} ({len(group)} misclassified) --")
    print(sample.to_string(index=False))
    print()

# %% Calibration plot: confidence vs. accuracy
from sklearn.model_selection import cross_val_predict

# Get predicted probabilities from CV (needs method='predict_proba')
pipe_cal = make_pipeline()
y_proba_cv = cross_val_predict(
    pipe_cal, X, y,
    cv=StratifiedGroupKFold(n_splits=5),
    groups=groups,
    method="predict_proba",
)
y_pred_cal  = pipe_cal.classes_[y_proba_cv.argmax(axis=1)] if hasattr(pipe_cal, "classes_") else y_pred_cv
confidence  = y_proba_cv.max(axis=1)

# Re-fit just to get classes_ order
pipe_cal.fit(X, y)
y_pred_cal = pd.Series(pipe_cal.classes_[y_proba_cv.argmax(axis=1)], index=y.index)
correct     = (y_pred_cal == y).astype(int)

cal_df = pd.DataFrame({"confidence": confidence, "correct": correct.values})
cal_df["bin"] = pd.cut(cal_df["confidence"], bins=np.arange(0, 1.05, 0.05))

binned = cal_df.groupby("bin", observed=True).agg(
    accuracy=("correct", "mean"),
    count=("correct", "size"),
).reset_index()

_dark  = CATEGORY_COLORS["Music"]    # dark colour for line + perfect calibration
_light = CATEGORY_COLORS["Theatre"]  # light colour for bars

fig, ax1 = plt.subplots(figsize=(7, 4))
ax2 = ax1.twinx()

ax2.bar(binned.index, binned["count"], alpha=0.5, color=_light, label="Count")
ax2.set_ylabel("Number of predictions")

ax1.plot(binned.index, binned["accuracy"], marker="o", color=_dark, label="Accuracy", zorder=3)
perfect_y = [(i + 0.5) / len(binned) for i in range(len(binned))]
ax1.plot(binned.index, perfect_y, color=_dark, linestyle="--", alpha=0.4, label="Perfect calibration", zorder=3)
ax1.set_ylim(0, 1)
ax1.set_ylabel("Accuracy")
ax1.set_xlabel("Confidence bin")
ax1.set_xticks(binned.index)
ax1.set_xticklabels([str(b) for b in binned["bin"]], rotation=45, ha="right", fontsize=7)

#ax1.set_title("Calibration: confidence vs. accuracy (5-fold CV)")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
leg = ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
leg.set_zorder(4)
plt.tight_layout()
plt.savefig("../figs/calibration_confidence_vs_accuracy_gold_original.pdf", bbox_inches="tight")
plt.show()

# Print summary table
print(binned[["bin", "accuracy", "count"]].to_string(index=False))

# %% Save model components for later use (vectorizer and classifier)
import joblib

CV_MODEL_PATH = "../models/category_classifier_cv.joblib"
vectorizer.fit(X)
clf.fit(vectorizer.transform(X), y)
joblib.dump({"vectorizer": vectorizer, "clf": clf, "classes": clf.classes_}, CV_MODEL_PATH)
print(f"CV model saved to '{CV_MODEL_PATH}'.")

# %% Train final model on all data (use this for predicting the 80k sheet)
import joblib

MODEL_PATH = "../models/category_classifier_gold_original.joblib"

vectorizer.fit(X)
X_all = vectorizer.transform(X)
clf.fit(X_all, y)

joblib.dump({"vectorizer": vectorizer, "clf": clf, "classes": clf.classes_}, MODEL_PATH)
print(f"Model saved to '{MODEL_PATH}'.")
print(f"Vocabulary size: {len(vectorizer.vocabulary_):,}")

# %% Load saved model (run this instead of retraining)
# import joblib
# MODEL_PATH = "../models/category_classifier_gold_original.joblib"
# saved = joblib.load(MODEL_PATH)
# vectorizer, clf = saved["vectorizer"], saved["clf"]
# print(f"Model loaded from '{MODEL_PATH}'.")

# %% Sanity-check: predict a few titles manually
test_titles = [
    "Bibelen",
    "Arithmetik for Begyndere",
    "Lovsamling for Danmark",
    "Flora Danica",
    "Napoleons Felttog i Rusland",
    "Almanak for Aaret 1842",
    "Hamlets Tragedie",
]
test_vec = vectorizer.transform(test_titles)
test_pred = clf.predict(test_vec)
test_proba = clf.predict_proba(test_vec).max(axis=1)

for title, pred, conf in zip(test_titles, test_pred, test_proba):
    print(f"  {title!r:50s}  →  {pred}  ({conf:.0%})")


# %% Sanity-check: 50 random 'book' titles from the Google Sheet
SPREADSHEET_ID   = "1f_uY1KrAxTghfCwcw6eilDmUufqlggsUyDJIcQYDtvM"
SHEET_NAME       = "books_only_with_split_author_names"

from google.oauth2.service_account import Credentials
import gspread

scopes   = ["https://www.googleapis.com/auth/spreadsheets"]
creds    = Credentials.from_service_account_file(CREDENTIALS_FILE, scopes=scopes)
gc       = gspread.authorize(creds)
ws       = gc.open_by_key(SPREADSHEET_ID).worksheet(SHEET_NAME)
raw      = ws.get_all_values()
sheet_df = pd.DataFrame(raw[1:], columns=raw[0])
sheet_df = sheet_df.apply(lambda col: col.str.strip() if col.dtype == object else col)
sheet_df.replace("", pd.NA, inplace=True)

sample_df = (
    sheet_df[
        (sheet_df["category"] == "book") &
        sheet_df["clean_title"].notna()
    ]
    .drop_duplicates(subset="clean_title")
    .sample(50, random_state=42)
)

sample_df = sample_df.copy()
sample_df["full_name"] = sample_df["full_name"].fillna("")
sample_input = sample_df["clean_title"] + " | " + sample_df["full_name"]

sample_vec  = vectorizer.transform(sample_input)
sample_pred = clf.predict(sample_vec)
sample_conf = clf.predict_proba(sample_vec).max(axis=1)

print("=== 50 random 'book' titles from the sheet ===\n")
for (_, row), pred, conf in sorted(
    zip(sample_df.iterrows(), sample_pred, sample_conf), key=lambda x: x[1]
):
    print(f"  {row['clean_title']!r:55s}  {row['full_name']:25s}  →  {pred}  ({conf:.0%})")


# %% Predict and write category_predicted + confidence to the source sheet
CONFIDENCE_THRESHOLD = 0.3
SOURCE_SHEET_NAME    = "books_only_with_split_author_names"
DRY_RUN              = False

sh        = gc.open_by_key(SPREADSHEET_ID)
source_ws = sh.worksheet(SOURCE_SHEET_NAME)
raw       = source_ws.get_all_values()
header    = raw[0]
all_rows  = raw[1:]

# Ensure the two extra columns exist; expand the grid first if needed
cols_to_add = [c for c in ["category_predicted", "confidence"] if c not in header]
if cols_to_add:
    source_ws.resize(rows=source_ws.row_count, cols=len(header) + len(cols_to_add))
    for col_name in cols_to_add:
        header.append(col_name)
        source_ws.update_cell(1, len(header), col_name)
    # Re-fetch rows now that the grid has extra columns
    all_rows = source_ws.get_all_values()[1:]

cat_pred_col = header.index("category_predicted") + 1  # 1-based
confidence_col = header.index("confidence") + 1
nr_col       = header.index("nr")
cat_col      = header.index("category")
title_col    = header.index("clean_title")
name_col     = header.index("full_name")

# Only predict rows that: are category 'book', have a clean_title, not yet predicted
to_predict = [
    (i + 2, row)   # i+2 = 1-based sheet row (skip header)
    for i, row in enumerate(all_rows)
    if row[cat_col].strip() == "book"
    and row[title_col].strip()
    and not (row[cat_pred_col - 1].strip() if len(row) >= cat_pred_col else "")  # not yet predicted
]

print(f"Rows to predict: {len(to_predict):,}")

if not to_predict:
    print("Nothing to predict — all eligible rows already have a prediction.")
else:
    sheet_rows, rows = zip(*to_predict)
    titles   = [r[title_col].strip() for r in rows]
    authors  = [r[name_col].strip() for r in rows]
    inputs   = [t + " | " + a for t, a in zip(titles, authors)]

    proba      = clf.predict_proba(vectorizer.transform(inputs))
    pred_label = clf.classes_[proba.argmax(axis=1)]
    confidence = proba.max(axis=1)

    above = sum(c >= CONFIDENCE_THRESHOLD for c in confidence)
    print(f"Above {CONFIDENCE_THRESHOLD:.0%} threshold: {above:,} / {len(to_predict):,}")
    print("\nPredicted category distribution (above threshold):")
    import collections
    print(dict(collections.Counter(
        p for p, c in zip(pred_label, confidence) if c >= CONFIDENCE_THRESHOLD
    )))

    if DRY_RUN:
        print("\n[DRY RUN] Set DRY_RUN = False to write.")
    else:
        updates = []
        for sheet_row, pred, conf in zip(sheet_rows, pred_label, confidence):
            if conf >= CONFIDENCE_THRESHOLD:
                updates.append(gspread.Cell(row=sheet_row, col=cat_pred_col, value=pred))
                updates.append(gspread.Cell(row=sheet_row, col=confidence_col, value=round(float(conf), 4)))

        import time
        CHUNK = 500
        for i in range(0, len(updates), CHUNK):
            source_ws.update_cells(updates[i:i+CHUNK], value_input_option="RAW")
            print(f"  Written: {min(i+CHUNK, len(updates)):,} / {len(updates):,}")
            time.sleep(1.5)
        print("Done.")

# %% Fill category_predicted for journals and almanacs directly (no model needed)
import time

CATEGORY_MAP = {
    "journal":           "Subscription journals",
    "almanac_calendar":  "Almanacs and other light readings",
}
DRY_RUN_FILL = False

updates_fill = []
for i, row in enumerate(all_rows):
    cat = row[cat_col].strip()
    if cat not in CATEGORY_MAP:
        continue
    already = row[cat_pred_col - 1].strip() if len(row) >= cat_pred_col else ""
    if already:
        continue  # skip if already filled
    sheet_row = i + 2
    updates_fill.append(gspread.Cell(row=sheet_row, col=cat_pred_col, value=CATEGORY_MAP[cat]))

print(f"Rows to fill: {len(updates_fill):,}")
for cat, label in CATEGORY_MAP.items():
    n = sum(1 for u in updates_fill if u.value == label)
    print(f"  {cat}: {n:,} → '{label}'")

if DRY_RUN_FILL:
    print("\n[DRY RUN] Set DRY_RUN_FILL = False to write.")
else:
    CHUNK = 500
    for i in range(0, len(updates_fill), CHUNK):
        source_ws.update_cells(updates_fill[i:i+CHUNK], value_input_option="RAW")
        print(f"  Written: {min(i+CHUNK, len(updates_fill)):,} / {len(updates_fill):,}")
        time.sleep(1.5)
    print("Done.")

# %%

# %% Count TRUE / FALSE / empty in 'correct' per confidence band
sample_ws  = gc.open_by_key(SPREADSHEET_ID).worksheet(SAMPLE_SHEET)
sample_raw = sample_ws.get_all_values()
sample_df  = pd.DataFrame(sample_raw[1:], columns=sample_raw[0])
sample_df  = sample_df.apply(lambda col: col.str.strip() if col.dtype == object else col)

def classify_correct(val):
    if val.upper() == "TRUE":
        return "TRUE"
    elif val.upper() == "FALSE":
        return "FALSE"
    else:
        return "empty"

sample_df["correct_class"] = sample_df["correct"].apply(classify_correct)

counts = (
    sample_df
    .groupby(["confidence_band", "correct_class"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=["TRUE", "FALSE", "empty"], fill_value=0)
)
counts["total"] = counts.sum(axis=1)
counts["pct_correct"] = (counts["TRUE"] / counts[["TRUE", "FALSE"]].sum(axis=1) * 100).round(1)

print(counts.to_string())

# %% Refresh all_rows from the sheet (run this before re-running author-fill without redoing predictions)
_raw_refresh  = source_ws.get_all_values()
header        = _raw_refresh[0]
all_rows      = _raw_refresh[1:]
name_col      = header.index("full_name") + 1
cat_pred_col  = header.index("category_predicted") + 1
confidence_col = header.index("confidence") + 1
title_col     = header.index("clean_title") + 1
print(f"Refreshed: {len(all_rows):,} rows")

# %% Fill unpredicted rows using the most common predicted category of the same author
import collections
import time

DRY_RUN_AUTHOR = False

# Build author → Counter of predicted categories (from already-predicted rows)
author_cat_counts = collections.defaultdict(collections.Counter)
for row in all_rows:
    author = row[name_col].strip()
    pred   = row[cat_pred_col - 1].strip() if len(row) >= cat_pred_col else ""
    if author and pred:
        author_cat_counts[author][pred] += 1

# Find unpredicted rows that have a known author with predictions
updates_author = []
for i, row in enumerate(all_rows):
    pred = row[cat_pred_col - 1].strip() if len(row) >= cat_pred_col else ""
    if pred:
        continue  # already predicted
    author = row[name_col].strip()
    if not author or author not in author_cat_counts:
        continue
    best_cat = author_cat_counts[author].most_common(1)[0][0]
    sheet_row = i + 2
    updates_author.append((sheet_row, best_cat))

print(f"Rows to fill by author: {len(updates_author):,}")
print("Category distribution:")
print(dict(collections.Counter(cat for _, cat in updates_author)))

if DRY_RUN_AUTHOR:
    print("\n[DRY RUN] Set DRY_RUN_AUTHOR = False to write.")
else:
    cells = []
    for sheet_row, best_cat in updates_author:
        cells.append(gspread.Cell(row=sheet_row, col=cat_pred_col,   value=best_cat))
        cells.append(gspread.Cell(row=sheet_row, col=confidence_col, value="author"))

    CHUNK = 500
    for i in range(0, len(cells), CHUNK):
        source_ws.update_cells(cells[i:i+CHUNK], value_input_option="RAW")
        print(f"  Written: {min(i+CHUNK, len(cells)):,} / {len(cells):,}")
        time.sleep(1.5)
    print("Done.")

# %% Count unique clean_titles with no category_predicted
_raw_refresh = source_ws.get_all_values()
header       = _raw_refresh[0]
all_rows     = _raw_refresh[1:]
cat_pred_col = header.index("category_predicted") + 1
title_col    = header.index("clean_title") + 1

unpredicted = [
    row[title_col - 1].strip()
    for row in all_rows
    if len(row) >= title_col and row[title_col - 1].strip()
    and not (row[cat_pred_col - 1].strip() if len(row) >= cat_pred_col else "")
]

unique_unpredicted = set(unpredicted)
print(f"Rows with clean_title and no category_predicted: {len(unpredicted):,}")
print(f"Unique clean_titles with no category_predicted:  {len(unique_unpredicted):,}")

# %% Tag unpredicted rows as 'Untagged' in category_predicted
cells_untagged = []
for i, row in enumerate(all_rows, start=2):
    pred = row[cat_pred_col - 1].strip() if len(row) >= cat_pred_col else ""
    if not pred:
        cells_untagged.append(gspread.Cell(row=i, col=cat_pred_col, value="Untagged"))

print(f"Rows to tag as Untagged: {len(cells_untagged):,}")

CHUNK = 500
for i in range(0, len(cells_untagged), CHUNK):
    source_ws.update_cells(cells_untagged[i:i+CHUNK], value_input_option="RAW")
    print(f"  Written: {min(i+CHUNK, len(cells_untagged)):,} / {len(cells_untagged):,}")
    time.sleep(1.5)
print("Done.")

# %% Sample 100 unique titles per confidence band and write to a new sheet
SAMPLE_SHEET = "random_sample_confidence_check"
SAMPLE_SIZE  = 100
RANDOM_SEED  = 42

BANDS = [
    (0.0, 0.1),
    (0.1, 0.2),
    (0.2, 0.3),
    (0.3, 0.4),
    (0.4, 0.5),
]

# Build a DataFrame from all_rows for easy filtering
df_all = pd.DataFrame(all_rows, columns=header)
df_all = df_all.apply(lambda col: col.str.strip() if col.dtype == object else col)
df_all.replace("", pd.NA, inplace=True)

# For rows without a numeric confidence, run the model to get scores (read-only, no writes)
unpred_mask = (
    df_all["clean_title"].notna() &
    df_all["category"].eq("book") &
    (df_all["confidence"].isna() | pd.to_numeric(df_all["confidence"].str.replace(",", ".", regex=False), errors="coerce").isna())
)
if unpred_mask.any():
    print(f"Running model on {unpred_mask.sum():,} unpredicted rows to get confidence scores...")
    unpred_df = df_all[unpred_mask].copy()
    unpred_df["full_name"] = unpred_df["full_name"].fillna("")
    inputs = unpred_df["clean_title"] + " | " + unpred_df["full_name"]
    proba  = clf.predict_proba(vectorizer.transform(inputs))
    df_all.loc[unpred_mask, "category_predicted"] = clf.classes_[proba.argmax(axis=1)]
    df_all.loc[unpred_mask, "confidence"] = proba.max(axis=1).round(4).astype(str)

# Keep only rows with a numeric confidence and a clean_title
df_conf = df_all[df_all["confidence"].notna() & df_all["clean_title"].notna()].copy()
df_conf["confidence_num"] = pd.to_numeric(df_conf["confidence"].str.replace(",", ".", regex=False), errors="coerce")
df_conf = df_conf[df_conf["confidence_num"].notna()]

parts = []
for lo, hi in BANDS:
    band = df_conf[
        (df_conf["confidence_num"] >= lo) &
        (df_conf["confidence_num"] <  hi)
    ].drop_duplicates(subset="clean_title")
    n = min(SAMPLE_SIZE, len(band))
    sample = band.sample(n, random_state=RANDOM_SEED)
    sample = sample.copy()
    sample["confidence_band"] = f"{lo}–{hi}"
    parts.append(sample)
    print(f"  {lo}–{hi}: {len(band):,} unique titles available → sampled {n}")

sample_df_out = pd.concat(parts).sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
out_cols = list(dict.fromkeys(list(header) + ["confidence_band"]))  # deduplicate, preserve order
sample_df_out = sample_df_out.loc[:, ~sample_df_out.columns.duplicated()]
sample_df_out = sample_df_out.reindex(columns=out_cols).fillna("")

print(f"\nTotal sample rows: {len(sample_df_out):,}")

# Write to new tab
existing = [w.title for w in sh.worksheets()]
if SAMPLE_SHEET in existing:
    print(f"Sheet '{SAMPLE_SHEET}' exists — clearing.")
    samp_ws = sh.worksheet(SAMPLE_SHEET)
    samp_ws.clear()
else:
    print(f"Creating sheet '{SAMPLE_SHEET}'.")
    samp_ws = sh.add_worksheet(title=SAMPLE_SHEET, rows=len(sample_df_out) + 5, cols=len(out_cols))

data = [out_cols] + sample_df_out.values.tolist()
samp_ws.update("A1", data, value_input_option="RAW")
print(f"Written to '{SAMPLE_SHEET}'.")

# %% Count TRUE / FALSE / empty in 'correct' per confidence band
sample_ws  = gc.open_by_key(SPREADSHEET_ID).worksheet(SAMPLE_SHEET)
sample_raw = sample_ws.get_all_values()
sample_df  = pd.DataFrame(sample_raw[1:], columns=sample_raw[0])
sample_df  = sample_df.apply(lambda col: col.str.strip() if col.dtype == object else col)

def classify_correct(val):
    if val.upper() == "TRUE":
        return "TRUE"
    elif val.upper() == "FALSE":
        return "FALSE"
    else:
        return "empty"

sample_df["correct_class"] = sample_df["correct"].apply(classify_correct)

counts = (
    sample_df
    .groupby(["confidence_band", "correct_class"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=["TRUE", "FALSE", "empty"], fill_value=0)
)
counts["total"] = counts.sum(axis=1)
counts["pct_correct"] = (counts["TRUE"] / counts[["TRUE", "FALSE"]].sum(axis=1) * 100).round(1)

print(counts.to_string())

# %% Plot confidence values from random_sample_confidence_check, coloured by TRUE/FALSE
plot_df = sample_df[sample_df["correct_class"].isin(["TRUE", "FALSE"])].copy()
plot_df["confidence_num"] = (
    plot_df["confidence"]
    .str.replace(",", ".", regex=False)
    .pipe(pd.to_numeric, errors="coerce")
)
plot_df = plot_df.dropna(subset=["confidence_num"]).sort_values("confidence_num").reset_index(drop=True)

colors = plot_df["correct_class"].map({"TRUE": CATEGORY_COLORS["History, philosophy and biographies"], "FALSE": CATEGORY_COLORS["Music"]})

fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(plot_df["confidence_num"], plot_df.index, c=colors, s=20, alpha=0.7)

# Legend
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=CATEGORY_COLORS["History, philosophy and biographies"], markersize=8, label="TRUE"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=CATEGORY_COLORS["Music"], markersize=8, label="FALSE"),
]
ax.legend(handles=legend_elements)
ax.set_xlabel("Confidence")
ax.set_ylabel("Sample (sorted by confidence)")
ax.set_title("Confidence scores — random sample (TRUE / FALSE)")
plt.tight_layout()
plt.show()

# %% Histogram of confidence distribution in books_only_with_split_author_names
hist_ws  = gc.open_by_key(SPREADSHEET_ID).worksheet(SHEET_NAME)
hist_raw = hist_ws.get_all_values()
hist_df  = pd.DataFrame(hist_raw[1:], columns=hist_raw[0])
hist_df  = hist_df.apply(lambda col: col.str.strip() if col.dtype == object else col)

hist_df["confidence_num"] = (
    hist_df["confidence"]
    .replace("", pd.NA)
    .str.replace(",", ".", regex=False)
    .pipe(pd.to_numeric, errors="coerce")
)

conf_all = hist_df["confidence_num"].dropna()

# Unique titles: one row per (full_name, clean_title), keep first occurrence
hist_unique = (
    hist_df[hist_df["confidence_num"].notna()]
    .dropna(subset=["clean_title"])
    .drop_duplicates(subset=["full_name", "clean_title"])
)
conf_unique = hist_unique["confidence_num"]

fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=False)

axes[0].hist(conf_all, bins=20, range=(0, 1), color=CATEGORY_COLORS["Music"], edgecolor="white")
axes[0].set_xlabel("Confidence")
axes[0].set_ylabel("Number of predictions")
axes[0].set_title(f"All rows (n={len(conf_all):,})")

axes[1].hist(conf_unique, bins=20, range=(0, 1), color=CATEGORY_COLORS["Theatre"], edgecolor="white")
axes[1].set_xlabel("Confidence")
axes[1].set_ylabel("Number of unique titles")
axes[1].set_title(f"Unique (author + clean_title) (n={len(conf_unique):,})")

plt.suptitle("Confidence distribution")
plt.tight_layout()
plt.show()
print("All rows:")
print(conf_all.describe())
print("\nUnique titles:")
print(conf_unique.describe())

# %% Write gold corrections from random_sample_confidence_check back to source sheet
# TRUE  → set confidence = "gold"
# FALSE → set category_predicted = category_correct, set confidence = "gold"

import time

gold_ws      = gc.open_by_key(SPREADSHEET_ID).worksheet(SAMPLE_SHEET)
gold_raw     = gold_ws.get_all_values()
gold_df      = pd.DataFrame(gold_raw[1:], columns=gold_raw[0])
gold_df      = gold_df.apply(lambda col: col.str.strip() if col.dtype == object else col)
gold_checked = gold_df[gold_df["correct"].str.upper().isin(["TRUE", "FALSE"])].copy()
print(f"Gold rows to process: {len(gold_checked):,} ({gold_checked['correct'].str.upper().eq('TRUE').sum()} TRUE, {gold_checked['correct'].str.upper().eq('FALSE').sum()} FALSE)")

# Reload source sheet fresh
src_ws   = gc.open_by_key(SPREADSHEET_ID).worksheet(SHEET_NAME)
src_raw  = src_ws.get_all_values()
src_header = src_raw[0]
cat_pred_col = src_header.index("category_predicted") + 1
conf_col     = src_header.index("confidence") + 1
name_col     = src_header.index("full_name") + 1
title_col    = src_header.index("clean_title") + 1

# Build lookup: (full_name, clean_title) → list of 1-indexed row numbers in source
from collections import defaultdict
lookup = defaultdict(list)
for i, row in enumerate(src_raw[1:], start=2):
    fn  = row[name_col  - 1].strip() if len(row) >= name_col  else ""
    ct  = row[title_col - 1].strip() if len(row) >= title_col else ""
    lookup[(fn, ct)].append(i)

cells = []
skipped = 0
for _, grow in gold_checked.iterrows():
    key = (grow.get("full_name", "").strip(), grow.get("clean_title", "").strip())
    rows = lookup.get(key, [])
    if not rows:
        skipped += 1
        continue
    for src_row in rows:
        cells.append(gspread.Cell(row=src_row, col=conf_col, value="gold"))
        if grow["correct"].strip().upper() == "FALSE":
            cells.append(gspread.Cell(row=src_row, col=cat_pred_col, value=grow["category_correct"].strip()))

print(f"Cells to write: {len(cells):,}  |  skipped (no match): {skipped}")

CHUNK = 500
for i in range(0, len(cells), CHUNK):
    src_ws.update_cells(cells[i:i+CHUNK], value_input_option="RAW")
    print(f"  Written: {min(i+CHUNK, len(cells)):,} / {len(cells):,}")
    time.sleep(1.5)
print("Done.")

# %% Clear category_predicted and confidence for rows with confidence < 0.35
CONF_THRESHOLD = 0.35

clear_ws  = gc.open_by_key(SPREADSHEET_ID).worksheet(SHEET_NAME)
clear_raw = clear_ws.get_all_values()
clear_header = clear_raw[0]
c_cat_pred = clear_header.index("category_predicted") + 1
c_conf     = clear_header.index("confidence") + 1

cells_clear = []
for i, row in enumerate(clear_raw[1:], start=2):
    conf_val = row[c_conf - 1].strip() if len(row) >= c_conf else ""
    if not conf_val:
        continue
    conf_num = pd.to_numeric(conf_val.replace(",", "."), errors="coerce")
    if pd.isna(conf_num) or conf_num >= CONF_THRESHOLD:
        continue
    cells_clear.append(gspread.Cell(row=i, col=c_cat_pred, value=""))
    cells_clear.append(gspread.Cell(row=i, col=c_conf,     value=""))

print(f"Rows to clear: {len(cells_clear) // 2:,}")

CHUNK = 500
for i in range(0, len(cells_clear), CHUNK):
    clear_ws.update_cells(cells_clear[i:i+CHUNK], value_input_option="RAW")
    print(f"  Written: {min(i+CHUNK, len(cells_clear)):,} / {len(cells_clear):,}")
    time.sleep(1.5)
print("Done.")

# %%
