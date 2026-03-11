source("R/utils.R")

# Read data ----------------------------------------------------------------
data <- read_parquet("artifacts/share.parquet") %>%
  mutate(
    SSP_bin = cut(ex009_, breaks = seq(0, 1, by = 0.1),
                  labels = sprintf("%d-%d", head(seq(0, 100, by = 10), -1), tail(seq(0, 100, by = 10), -1)),
                  include.lowest = TRUE, right = TRUE),
    SSP_survived = if_else(target == 1, "died", "survived")
  )


# CDF by mortality status ------------------------------------------------------
cumulative_tbl <- data %>%
  group_by(SSP_survived, SSP_bin) %>%
  summarise(n = n(), .groups = "drop_last") %>%
  mutate(frac = n / sum(n)) %>%
  group_by(SSP_survived) %>%
  mutate(cum_frac = cumsum(frac)) %>%
  ungroup()

ssp_cdf <- ggplot(cumulative_tbl, aes(x = SSP_bin, y = cum_frac * 100, fill = SSP_survived)) +
  geom_col(position = "dodge") +
  labs(
    x = "Subjective Survival Probability (SSP) in %",
    y = "Cumulative Fraction (%)",
    fill = "Mortality Status at Target Age"
  ) +
  scale_fill_manual(
    values = c(died = colors$base, survived = colors$contrast),
    labels = c(died = "Died before target age", survived = "Survived to target age")
  ) +
  theme_ssp() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  add_legend(0.25, 0.9)

ggsave("out/1_data/ssp_cdf.pdf", ssp_cdf, width = 4, height = 4, create.dir = TRUE)

# SSP histograms ----------------------------------------------------------------------
ssp_pdf <- data %>%
  ggplot(aes(x = SSP_bin)) +
  geom_bar(fill = colors$contrast, width = 0.7) +
  labs(
    x = "Subjective Survival Probability (SSP) in %",
    y = "Count"
  ) +
  theme_ssp() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

ggsave("out/1_data/ssp_pdf.pdf", ssp_pdf, width = 4, height = 4, create.dir = TRUE)

ssp_pdf_survival <- data %>%
  count(SSP_bin, SSP_survived, name = "n") %>%
  group_by(SSP_survived) %>%
  mutate(frac = n / sum(n) * 100) %>%
  ungroup() %>%
  ggplot(aes(x = SSP_bin, y = frac, fill = SSP_survived)) +
  geom_col(position = "dodge") +
  labs(
    x = "Subjective Survival Probability (SSP) in %",
    y = "Fraction (%)",
    fill = "Mortality Status at Target Age"
  ) +
  scale_fill_manual(
    values = c(died = colors$base, survived = colors$contrast),
    labels = c(died = "Died before target age", survived = "Survived to target age")
  ) +
  theme_ssp() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  add_legend(0.75, 0.9)

ggsave("out/1_data/ssp_pdf_survival.pdf", ssp_pdf_survival, width = 4, height = 4, create.dir = TRUE)

#  Survival rate by SSP bin  -------------------------------------------
ssp_summary <- data %>%
  group_by(SSP_bin) %>%
  summarise(
    n = n(),
    survived = mean(SSP_survived == "survived", na.rm = TRUE),
    .groups = "drop"
  )

ssp_dist_plot <- ssp_summary %>%
  mutate(
    bin_start = as.numeric(str_extract(SSP_bin, "\\d+")) + 5,
    bin_end = as.numeric(str_extract(str_replace_all(SSP_bin, "%", ""), "\\d+$")) + 5,
    survived = survived * 100,
    SSP_bin = str_replace_all(SSP_bin, "%", "")
  ) %>%
  ggplot(aes(x = SSP_bin, y = survived)) +
  geom_col(fill = colors$contrast, width = 0.5) +
  theme_ssp() +
  ylab("Survived (%)") +
  xlab("Subjective Survival Probability (SSP) in %") +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  geom_point(aes(y = bin_end - 10), color = "black") +
  geom_errorbar(
    aes(ymin = bin_start - 5, ymax = bin_end - 5),
    width = 0.3, linewidth = 0.7, color = "black"
  )

ggsave("out/1_data/ssp_dist_plot.pdf", ssp_dist_plot, width = 4, height = 4, create.dir = TRUE)

#  Key sample statistics -----------------------------------------------------
more_than_x_interviews <- function(x) {
  data_raw %>%
    group_by(mergeid) %>%
    summarise(n = n(), .groups = "drop") %>%
    filter(n == x) %>%
    nrow()
}

data_raw <- read_parquet("data/processed/share.parquet")
unique_indiviuals <- n_distinct(data_raw$mergeid)
more_than_1_interview <- more_than_x_interviews(1)
dead <- data_raw %>%
  group_by(mergeid) %>%
  summarise(died = mean(deceased_age > 0, na.rm = TRUE), .groups = "drop") %>%
  drop_na(died) %>%
  nrow()

data_stats <-
  bind_rows(
    tibble::enframe(c(
      `Unique individuals` = unique_indiviuals,
      `Individuals died` = dead,
      `Number of individuals` = nrow(data)
    ), name = "statistic", value = "value"),
    tibble(
      statistic = paste0("Individuals interviewed more than ", 1:7),
      value = sapply(1:7, function(x) more_than_x_interviews(x) / unique_indiviuals)
    )
  )

data_stats %>% readr::write_csv("out/1_data/data_stats.csv", col_names = TRUE)
