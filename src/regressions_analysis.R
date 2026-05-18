# =============================================================================
# Town effects in Danish book advertisements
# =============================================================================
# This script estimates whether predicted book advertisement categories are more
# or less likely to occur in provincial towns compared with Copenhagen.
#
# Town coefficients are log-odds relative to Copenhagen, controlling for year.
# Odds ratios are obtained by exponentiating the coefficients: exp(estimate).
# =============================================================================


# import packages
required_packages <- c(
    "dplyr",
    "tidyr",
    "ggplot2",
    "showtext"
)

missing_packages <- required_packages[
    !required_packages %in% rownames(installed.packages())
]

if (length(missing_packages) > 0) {
    stop(
        "Missing required package(s): ",
        paste(missing_packages, collapse = ", "),
        "\nInstall them before running this script."
    )
}

library(dplyr)
library(tidyr)
library(ggplot2)
library(showtext)


# Path setup
# This script assumes it is run from the `src/` directory of the repository.
# Input data has to be in `../data/`.
# Figures are saved to `../figs/`.

data_dir <- "../data"
fig_dir <- "../figs"

input_file <- file.path(data_dir, "books_for_r.csv")

dir.create(data_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)


# font setup

font_family <- "Roboto Condensed"
font_path <- "~/Library/Fonts/RobotoCondensed-VariableFont_wght.ttf"

if (file.exists(path.expand(font_path))) {
    font_add(
        family = font_family,
        regular = path.expand(font_path)
    )
    showtext_auto()
} else {
    message("Roboto Condensed font not found. Using default ggplot font.")
    font_family <- ""
}


# Colour palettes

CATEGORY_COLORS <- c(
    "Agriculture, household and artisanship" = "#C2B748",
    "Almanacs and other light readings"      = "#E9D758",
    "Education and Bildung"                  = "#FAF2BA",
    "History, philosophy and biographies"    = "#297373",
    "Law, politics and government"           = "#4FA5A5",
    "Literature and personal writings"       = "#B3DCDC",
    "Music"                                  = "#CC6942",
    "Religion, theology and psalms"          = "#FF8552",
    "Theatre"                                = "#FFAA84",
    "Unknown"                                = "#FFE1D6"
)

TOWN_COLORS <- c(
    "Copenhagen" = "#297373",
    "Odense"     = "#CC6942",
    "Aalborg"    = "#E9D758",
    "Aarhus"     = "#4FA5A5",
    "Viborg"     = "#FF8552",
    "Ribe"       = "#C2B748",
    "Maribo"     = "#B3DCDC",
    "Thisted"    = "#FFAA84",
    "Slagelse"   = "#FAF2BA"
)

## optional
# functions to interpret logs

format_p_value <- function(p) {
    ifelse(p < 0.001, "<.001", sprintf("%.3f", p))
}

interpret_log_odds <- function(log_odds) {
    odds_ratio <- exp(log_odds)

    if (odds_ratio >= 1) {
        sprintf(
            "%.1fx more likely",
            odds_ratio
        )
    } else {
        sprintf(
            "%.1fx less likely",
            1 / odds_ratio
        )
    }
}


## Load data + preparation
## This section reads the cleaned book advertisement data, extracts the year from
# the date column, harmonises category labels, and prepares the variables needed
# for the regression models.
# Check that the expected input file exists before trying to read it.

if (!file.exists(input_file)) {
    stop("Input file not found: ", input_file)
}


# Read
# Each row should correspond to one advertisement.
books <- read.csv(input_file, stringsAsFactors = FALSE)


# Convert the date column
# The category label "Untagged" is renamed to "Unknown".

books <- books %>%
    mutate(
        date = as.Date(date),
        year = as.integer(format(date, "%Y")),
        category_predicted = ifelse(
            category_predicted == "Untagged",
            "Unknown",
            category_predicted
        )
    )

# Keep only rows that have the three variables required for the analysis:
#  year
#  town
#  category_predicted

ads <- books %>%
    filter(
        !is.na(year),
        !is.na(town),
        !is.na(category_predicted)
    ) %>%
    mutate(
        town = factor(town),
        town = relevel(town, ref = "Copenhagen"),
        category_predicted = factor(category_predicted)
    )


# Store the category names as a sorted character vector.
categories <- unique(ads$category_predicted)


# Print a short summary of the dataset.
cat(sprintf(
    "N = %d advertisements, %d towns, %d categories\n",
    nrow(ads),
    nlevels(ads$town),
    length(categories)
))

# Print the category distribution.
cat("\n--- Category count distribution ---\n")
print(as.data.frame(sort(table(ads$category_predicted), decreasing = TRUE)))


# Regressions
# For each predicted category, a separate binary logistic regression is fitted:
#   is_category ~ year + town

counts <- ads %>%
    count(town, category_predicted) %>%
    rename(n = n)

# Fit one logistic regression model per category.
# lapply() loops over all category names stored in categories.

results <- do.call(rbind, lapply(categories, function(cat_name) {
    ads$is_cat <- as.integer(ads$category_predicted == cat_name)
    m <- glm(is_cat ~ year + town, data = ads, family = binomial)
    s <- summary(m)$coefficients

    # Keep only the town coefficients.
    town_rows <- grep("^town", rownames(s))
    # Turn the town coefficients into a clean data frame.
    df <- data.frame(
        category = cat_name,
        town = sub("^town", "", rownames(s)[town_rows]),
        estimate = s[town_rows, "Estimate"],
        se = s[town_rows, "Std. Error"],
        p_value = s[town_rows, "Pr(>|z|)"],
        stringsAsFactors = FALSE
    )
    # Add the raw count.
    merge(df, counts[counts$category_predicted == cat_name, c("town", "n")],
        by = "town", all.x = TRUE
    )
}))

# Combine the separate category-specific result tables into one table, confidence intervals + mark effects with *
results$lower <- results$estimate - 1.96 * results$se
results$upper <- results$estimate + 1.96 * results$se
results$significant <- results$p_value < 0.05
results$p_fmt <- ifelse(results$p_value < 0.001, "<.001", sprintf("%.3f", results$p_value))
# Create labels for the heatmap.
results$label_main <- ifelse(results$significant,
    sprintf("%.2f*", results$estimate),
    sprintf("%.2f", results$estimate)
)
# Create town labels with sample sizes.
town_n <- ads %>%
    count(town) %>%
    mutate(town_label = sprintf("%s\n(n=%d)", as.character(town), n))


write.csv(
    results,
    file.path(data_dir, "town_effects_per_category.csv"),
    row.names = FALSE
)

cat("Results saved\n")


# Export p-value table

pval_wide <- reshape(
    results[, c("category", "town", "p_value")],
    idvar = "category",
    timevar = "town",
    direction = "wide"
)

colnames(pval_wide) <- sub("p_value\\.", "", colnames(pval_wide))

pval_wide[, -1] <- lapply(
    pval_wide[, -1],
    function(x) ifelse(x < 0.001, "<0.001", sprintf("%.3f", x))
)

write.csv(
    pval_wide,
    file.path(data_dir, "pvalue_table.csv"),
    row.names = FALSE
)

cat("P-value table saved\n")


# This section creates a terminal matrix using odds-ratio interpretations.
results$interpreted <- ifelse(
    exp(results$estimate) >= 1,
    sprintf(
        "%.1fx more%s",
        exp(results$estimate),
        ifelse(results$significant, "*", "")
    ),
    sprintf(
        "%.1fx less%s",
        1 / exp(results$estimate),
        ifelse(results$significant, "*", "")
    )
)

mat <- reshape(
    results[, c("category", "town", "interpreted")],
    idvar = "category",
    timevar = "town",
    direction = "wide"
)

colnames(mat) <- sub("interpreted\\.", "", colnames(mat))

cat("\n--- town effects vs copenhagen (* = significant) ---\n")
print(mat, row.names = FALSE)

cat(sprintf(
    "%d / %d effects are significant\n",
    sum(results$significant),
    nrow(results)
))


# Heatmap of town effects

results$town_label <- town_n$town_label[match(results$town, town_n$town)]

p_heat <- ggplot(
    results,
    aes(
        x = town_label,
        y = category,
        fill = estimate
    )
) +
    geom_tile(
        color = "white",
        linewidth = 0.5
    ) +
    geom_text(
        aes(label = label_main),
        size = 3.8,
        vjust = 0.5,
        fontface = "bold"
    ) +
    scale_fill_gradient2(
        low = "#FF8552",
        mid = "white",
        high = "#E9D758",
        midpoint = 0,
        name = "Log-odds\nvs Copenhagen"
    ) +
    labs(
        x = "",
        y = ""
    ) +
    theme_minimal(base_family = font_family) +
    theme(
        axis.text.x = element_text(angle = 45, hjust = 1),
        plot.subtitle = element_text(hjust = 0.5),
        plot.margin = margin(4, 4, 4, 4)
    )

ggsave(
    file.path(fig_dir, "town_effects_heatmap.pdf"),
    p_heat,
    width = 10,
    height = 6.5
)

cat("Heatmap saved\n")

#  Dot plot with confidence intervals
# Faded points are non-significant effects.
# Error bars show approximate 95% confidence intervals.
# The dashed line marks no difference from Copenhagen.

sig <- results[results$significant, ]

p_dot <- ggplot(
    results,
    aes(
        x = estimate,
        y = town,
        color = category,
        alpha = significant
    )
) +
    geom_vline(
        xintercept = 0,
        linetype = "dashed",
        color = "grey60"
    ) +
    geom_errorbar(
        aes(
            xmin = lower,
            xmax = upper
        ),
        width = 0.3,
        orientation = "y"
    ) +
    geom_point(size = 2.5) +
    facet_wrap(~category, scales = "free_x") +
    scale_color_manual(values = CATEGORY_COLORS, guide = "none") +
    scale_alpha_manual(
        values = c("TRUE" = 1, "FALSE" = 0.25),
        guide = "none"
    ) +
    labs(
        x = "Log-odds vs Copenhagen",
        y = "",
        title = "Town effects per category (faded = not significant)"
    ) +
    theme_minimal(base_family = font_family) +
    theme(
        plot.title = element_text(hjust = 0.5)
    )

ggsave(
    file.path(fig_dir, "town_effects_dotplot.pdf"),
    p_dot,
    width = 16,
    height = 10
)

cat("Dot plot saved\n")

# Raw observed category proportions per town
# These are descriptive proportions only.

raw_props <- ads %>%
    count(town, category_predicted) %>%
    group_by(town) %>%
    mutate(
        proportion = n / sum(n)
    ) %>%
    ungroup()

p_raw <- ggplot(
    raw_props,
    aes(
        x = as.character(town),
        y = proportion,
        fill = as.character(town)
    )
) +
    geom_col() +
    facet_wrap(~category_predicted, scales = "free_y") +
    scale_fill_manual(values = TOWN_COLORS, guide = "none") +
    scale_y_continuous(labels = scales::percent) +
    labs(
        x = "",
        y = "Observed proportion",
        title = "Raw observed category proportions per town"
    ) +
    theme_minimal(base_family = font_family) +
    theme(
        axis.text.x = element_text(angle = 45, hjust = 1),
        plot.title = element_text(hjust = 0.5)
    )

ggsave(
    file.path(fig_dir, "raw_proportions_by_town.pdf"),
    p_raw,
    width = 14,
    height = 10
)

cat("Raw proportions plot saved\n")

# Category distribution plot

cat_df <- as.data.frame(sort(table(ads$category_predicted), decreasing = FALSE))
colnames(cat_df) <- c("category", "count")

p_cats <- ggplot(
    cat_df,
    aes(
        x = count,
        y = category,
        fill = category
    )
) +
    geom_col() +
    scale_fill_manual(values = CATEGORY_COLORS, guide = "none") +
    labs(
        x = "Number of advertisements",
        y = ""
    ) +
    theme_minimal(base_family = font_family) +
    theme(
        plot.title = element_text(hjust = 0.5)
    )

ggsave(
    file.path(fig_dir, "category_distribution.pdf"),
    p_cats,
    width = 8,
    height = 5
)

cat("Category distribution plot saved\n")


# Supplementary spearman correlation: population vs book ad share

population <- c(
    "Copenhagen" = 113000,
    "Odense"     = 8000,
    "Aarhus"     = 6000,
    "Aalborg"    = 6500,
    "Viborg"     = 3100,
    "Ribe"       = 2300,
    "Slagelse"   = 2700,
    "Thisted"    = 1600,
    "Maribo"     = 1000
)

town_share <- ads %>%
    count(town) %>%
    mutate(
        population = population[as.character(town)],
        share = n / sum(n)
    )

cor_test <- cor.test(
    town_share$population,
    town_share$share,
    method = "spearman"
)

cat("\n--- Spearman correlation: population vs share of book ads across towns ---\n")
cat(sprintf(
    "rho = %.3f, p = %.4f\n",
    cor_test$estimate,
    cor_test$p.value
))

print(town_share[, c("town", "population", "n", "share")])


# Supplementary spearman correlation: population vs book ad density
# Density is defined as:
#   number of book advertisements / total number of advertisements

total_ads <- c(
    Copenhagen = 233101,
    Odense = 178991,
    Aarhus = 146372,
    Aalborg = 101628,
    Viborg = 69222,
    Ribe = 63419,
    Slagelse = 47196,
    Thisted = 16288,
    Maribo = 55308
)

density_df <- town_share %>%
    mutate(
        total_ads = total_ads[as.character(town)],
        density = n / total_ads
    )

cor_density <- cor.test(
    density_df$population,
    density_df$density,
    method = "spearman"
)

cat("\n--- Spearman correlation: population vs book ad density (book ads / all ads) ---\n")
cat(sprintf(
    "rho = %.3f, p = %.4f\n",
    cor_density$estimate,
    cor_density$p.value
))

print(density_df[
    order(-density_df$density),
    c("town", "population", "n", "total_ads", "density")
])
