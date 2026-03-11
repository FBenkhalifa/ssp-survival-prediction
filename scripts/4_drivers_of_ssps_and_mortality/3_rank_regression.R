library(glue)
library(sandwich)
suppressPackageStartupMessages(library(lmtest))
suppressPackageStartupMessages(library(rstatix))
library(magrittr)
source("R/utils.R")

# Functions ---------------------------------------------------------
MODULES_FORMULA <- 'BR + CF + DN + PH + MH + GS'
BONFERRONI_ADJUSTED_LEVEL <- 1 - 0.05 / 24

estimate_ols <- function(data) {
  lm_model <- lm(as.formula(glue("rank ~ {MODULES_FORMULA} + run")),
                 data = data)

  lm_model %>%
    broom::tidy(conf.int = TRUE, conf.level = BONFERRONI_ADJUSTED_LEVEL) %>%
    mutate(method = 'ols')
}

estimate_ols_robust <- function(data) {
  lm_model <- lm(
    as.formula(glue("rank ~ {MODULES_FORMULA} + run")),
    data = data
  )
  vc <- sandwich::vcovHC(lm_model, type = "HC3")
  ct <- lmtest::coeftest(lm_model, vcov = vc, level = 1 - alpha / 32)

  ct %>%
    broom::tidy(conf.int = TRUE, conf.level = BONFERRONI_ADJUSTED_LEVEL) %>%
    mutate(method = "ols_robust")
}

estimate_blom <- function(data) {
  data_transformed <- data %>%
    mutate(rank_numeric = as.numeric(rank)) %>%
    group_by(run) %>%
    mutate(
      n_models = n_distinct(modules),
      rank_transformed = qnorm((rank_numeric - 0.375) / (n_models + 0.25))
    ) %>%
    ungroup()

  blom_model <- lm(as.formula(glue("rank_transformed ~ {MODULES_FORMULA} + run")), data = data_transformed)
  blom_model %>%
    broom::tidy(conf.int = TRUE, conf.level = BONFERRONI_ADJUSTED_LEVEL) %>%
    mutate(method = "blom")
}

plot_rank_effects <- function(df) {
  DODGE_WIDTH <- 0.3
  LEGEND_LABELS <- list(ssp = "Effect on SSP Predictions", osp = "Effect on Mortality Predictions")
  df %>%
    mutate(response = factor(if_else(response == "ssp", LEGEND_LABELS$ssp, LEGEND_LABELS$osp),
                             levels = c(LEGEND_LABELS$ssp, LEGEND_LABELS$osp))) %>%
    ggplot(aes(x = estimate, y = modules, color = response)) +
    geom_point(position = position_dodge(width = DODGE_WIDTH)) +
    geom_errorbar(aes(xmin = conf.low, xmax = conf.high), position = position_dodge(width = DODGE_WIDTH), width = 0.2) +
    scale_color_manual(values = c("#1a80bb", "#b8b8b8") %>% set_names(LEGEND_LABELS)) +
    labs(x = "Effect of Including Modules on Ranked Prediction Performances with 95% CI", y = "Controls") +
    geom_vline(xintercept = 0, linetype = "dashed") +
    theme_ssp()
}

# Load and build rank table (only what we need) -----------------------------
OSP_METRIC <- "balanced_accuracy"
SSP_METRIC <- "r2"

performances <-
  read_analysis_results('osp_predictions') %>%
    left_join(read_analysis_results('ssp_predictions'), by = c("run", "modules")) %>%
    mutate_stripped_modules() %>%
    convert_as_factor(modules, run) %>%
    filter(str_length(modules) < 10) %>%
    add_module_indicators() %>%
    pivot_longer(cols = where(is.numeric), names_to = "metric", values_to = "value") %>%
    filter(metric %in% c(OSP_METRIC, SSP_METRIC)) %>%
    group_by(metric, run) %>%
    mutate(rank = base::rank(-value, ties.method = "average"),
           response = factor(if_else(metric == OSP_METRIC, "osp", "ssp"), levels = c("ssp", "osp"))) %>%
    ungroup()


# Esiimate models ------------------------------------------------
rank_effects <- performances %>%
  group_by(response) %>%
  group_modify(~bind_rows(
    estimate_ols(.x),
    estimate_blom(.x),
    estimate_ols_robust(.x)
  ), .drop = TRUE) %>%
  filter(!grepl("\\d+|survival|metric|run|Intercept", term)) %>%
  mutate(modules = str_replace_all(term, c('TRUE' = ''))) %>%
  mutate_modules_to_readable() %>%
  order_modules_by(estimate, desc = TRUE)


# Plot OLS effects --------------------------------------------
bias_drivers <- rank_effects %>%
  filter(method == "ols") %>%
  plot_rank_effects() + add_legend(0.74, 0.93)

ggsave(bias_drivers, file = "out/4_drivers_of_ssps_and_mortality/bias_drivers.pdf",
       width = 7.5 / 1, height = 6 / 1, create.dir = TRUE)

# Plot robust effects ----------------------------
robust_bias_drivers <-
  rank_effects %>%
    filter(method != "ols") %>%
    plot_rank_effects() +
    facet_grid(
      ~method,
      scales = "free_x",
      labeller = labeller(method = c(
        blom = "Blom Transformation",
        ols_robust = "Robust OLS (HC3)"
      ))
    ) +
    add_legend(0.315, 0.93)

ggsave(robust_bias_drivers, file = "out/5_appendix/robust_bias_drivers.pdf",
       width = 10, height = 6, create.dir = TRUE)
