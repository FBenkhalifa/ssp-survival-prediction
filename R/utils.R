suppressPackageStartupMessages(library(glue))
suppressPackageStartupMessages(library(arrow))
suppressPackageStartupMessages(library(extrafont))
suppressPackageStartupMessages(library(forcats))
suppressPackageStartupMessages(library(broom))
suppressPackageStartupMessages(library(dplyr))
suppressPackageStartupMessages(library(ggplot2))
suppressPackageStartupMessages(library(tidyr))
suppressPackageStartupMessages(library(stringr))
suppressPackageStartupMessages(library(readr))


## Constants -------------------------------------------------------
ANALYSIS_DIRS <- list(
  linear_effects = "linear_effects",
  non_linear_effects = "non_linear_effects",
  added_value = "added_value",
  information_substitution = "information_substitution",
  ssp_predictions = "ssp_predictions",
  osp_predictions = "osp_predictions",
  focal_points = "focal_points",
  region_effects = "region_effects",
  region_non_linear_effects = "region_non_linear_effects"
)
MODULES <- c(
  "$",
  "BR",
  "CF",
  "DN",
  "PH",
  "MH",
  "GS")
READABLE_MODULE_LABELS <- c(
  "$" = "Baseline",
  BR = "Behavioral",
  CF = "Cognitive",
  DN = "Demographic",
  GS = "Grip Strength",
  MH = "Mental Health",
  PH = "Physical Health",
  "DN, PH, BR, MH, GS, CF" = "All"
)
colors <- list(
  base = "#b8b8b8",
  contrast = "#1a80bb"
)

## Data loading -------------------------------------------------------
read_analysis_results <- function(analysis_type) {
  # Validate analysis type
  if (!analysis_type %in% names(ANALYSIS_DIRS)) {
    msg <- paste("Invalid analysis_type. Must be one of:", paste(names(ANALYSIS_DIRS), collapse = ', '))
    stop(msg)
  }

  analysis_dir <- ANALYSIS_DIRS[[analysis_type]]
  artifacts_path <- paste0("artifacts/", analysis_dir)

  # Check if directory exists
  if (!dir.exists(artifacts_path)) {
    stop(paste("Analysis directory does not exist:", artifacts_path))
  }

  # Read all parquet files in the directory
  parquet_files <- list.files(artifacts_path, pattern = "\\.parquet$", full.names = TRUE)

  if (length(parquet_files) == 0) {
    warning(paste("No parquet files found in", artifacts_path))
    return(data.frame())
  }

  # Read and combine all files
  results_list <- lapply(parquet_files, function(file) {
    df <- arrow::read_parquet(file)
    return(df)
  })

  bind_rows(results_list)
}


## Readability helpers  --------------------------------------------------------------
mutate_stripped_modules <- function(df) {
  df %>% mutate(
    modules = str_replace_all(modules, "\\^", "") %>% str_to_upper()
  )
}

mutate_modules_to_readable <- function(df) {
  df %>%
    mutate(
      modules = coalesce(
        READABLE_MODULE_LABELS[modules],
        modules
      )
    )
}

add_module_indicators <- function(df, modules = MODULES) {
  # Initialize an empty list to hold the new columns
  new_columns <- list()

  # For each prefix, add an indicator column
  for (module in modules) {
    # Generate a valid column name by removing unwanted characters
    column_name <- str_replace_all(module, "\\^", "")
    column_name <- str_replace_all(column_name, ", ", "_")
    # Create the indicator column and add it to the list
    new_columns[[column_name]] <- str_detect(df$modules, fixed(module))
  }

  # Combine the new columns with the original tibble
  df <- bind_cols(df, as_tibble(new_columns))

  return(df)
}

order_modules_by <- function(df, by = effect, desc = FALSE) {
  df %>%
    mutate(modules = forcats::fct_reorder(modules, { { by } }, .desc = desc))
}

order_factor_by <- function(df, at, by, desc = FALSE) {
  df %>%
    mutate(
      { { at } } := forcats::fct_reorder({ { at } }, { { by } }, .desc = desc)
    )
}


## Plotting ----------------------------------------------------------------
fonts()
font <- 'Helvetica'

theme_ssp <- function() {
  ggplot2::theme_linedraw() +
    ggplot2::theme(
      legend.position = "None",
      legend.title = ggplot2::element_blank(),
      panel.grid.major = element_blank(), panel.grid.minor = element_blank(),
      panel.border = element_rect(colour = "black", fill = NA, linewidth = 1)
    ) + # TODO: Ceck that this works still
    theme(
      # Use a LaTeX-friendly font (serif) with consistent size.
      text = element_text(family = font, size = 12),
      axis.text = element_text(family = font, size = 12),
      axis.title = element_text(family = font, size = 12),
      plot.title = element_text(family = font, size = 14, hjust = 0.5)
    )
}

add_legend <- function(x, y) {
  theme(
    legend.position = c(x, y),
    legend.box.background = element_rect(colour = "black"),
    legend.box.margin = margin(t = 2, r = 2, b = 2, l = 2, unit = "pt"),  # Add padding inside the box
    legend.margin = margin(t = 0, r = 0, b = 0, l = 0, unit = "pt"),      # Remove negative margin
    strip.background = element_blank(),
    strip.text = element_text(color = "black")
  )
}



