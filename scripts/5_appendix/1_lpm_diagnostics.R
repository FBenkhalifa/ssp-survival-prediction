suppressPackageStartupMessages(library(readr))
source("R/utils.R")

lpm_linear_effects <-
  read_analysis_results(ANALYSIS_DIRS$linear_effects) %>%
    mutate_stripped_modules() %>%
    mutate_modules_to_readable() %>%
    order_modules_by(desc = FALSE) %>%
    select(modules, y_hat_max, y_hat_min, ("(y<0)%"), ("(y>1)%")) %>%
    mutate(modules = if_else(modules == "All", "All (Linear)", modules))

lpm_non_linear_effects <- read_analysis_results(ANALYSIS_DIRS$non_linear_effects) %>%
  select(y_hat_min:`(y>1)%`) %>%
  head(1) %>%
  mutate(modules = "All (Non-linear)")

lpm_diagnostics <- lpm_linear_effects %>%
  add_row(lpm_non_linear_effects) %>%
  mutate_if(is.numeric, ~round(., 3))

lpm_diagnostics %>%
  readr::write_csv("out/5_appendix/lpm_diagnostics.csv")