suppressPackageStartupMessages(library(rstatix))
library(ggpubr)
source("R/utils.R")

dietterich_5x2_test <- function(data) {
  variances <- vector()
  first_diff <- NULL
  for (replication in 0:4) {
    diffs <- vector()
    for (fold in 0:1) {
      pair <- data %>% filter(repeat_id == replication, fold_id == fold)
      A <- pair %>% filter(with_treatment)
      B <- pair %>% filter(!with_treatment)
      diff <- A[["performance"]] - B[["performance"]]
      diffs <- c(diffs, diff)
      if (fold == 0 & replication == 0) {
        first_diff <- diff
      }
    }
    diffs_bar <- mean(diffs)
    variance <- (diffs[1] - diffs_bar)^2 + (diffs[2] - diffs_bar)^2
    variances <- c(variances, variance)
  }
  se <- sqrt(mean(variances))
  t_statistic <- first_diff / se
  p_value <- 2 * (1 - pt(abs(t_statistic), df = 5))

  tibble(group1 = TRUE, group2 = FALSE, p = p_value, statistic = t_statistic, se = se)
}


# Load data ----------------------------------------------------------------
added_value <- read_analysis_results('added_value') %>%
  mutate_stripped_modules() %>%
  mutate_modules_to_readable() %>%
  pivot_longer(
    cols = c(roc_auc, balanced_accuracy_score),
    names_to = "metric",
    values_to = "performance"
  )

# Compute stats and p-values ----------------------------------------------------------------
summary <- added_value %>%
  group_by(modules, metric, with_treatment) %>%
  summarise(
    mean = mean(performance),
    ci_lower = quantile(performance, probs = 0.025, na.rm = TRUE),
    ci_upper = quantile(performance, probs = 0.975, na.rm = TRUE),
    .groups = "drop"
  )

t_tests <- added_value %>%
  group_by(modules, metric) %>%
  summarise(dietterich_5x2_test(pick(everything()))) %>%
  mutate(p.adj = p.adjust(p, method = "bonferroni"),
         is_significant = p.adj < 0.05
  ) %>%
  add_significance(p.col = "p.adj", cutpoints = c(0, 0.001, 0.01, 0.05, 1),
                   symbols = c("***", "**", "*", "ns"))


# Plot data ----------------------------------------------------------------
whisker_margin <- 0.3
plot_data <- summary %>%
  left_join(t_tests) %>%
  order_modules_by(mean, desc = TRUE) %>%
  mutate(
    x = as.numeric(factor(modules)) - 0.5,
    xmin = x + whisker_margin,
    xmax = x + 1 - whisker_margin,
    SSP_label = if_else(with_treatment, 'Fitted with SSPs', 'Fitted without SSPs')
  )

dodge_width <- 0.3
add_value_plot <- plot_data %>%
  ggplot(aes(x = modules, y = mean, color = SSP_label)) +
  geom_point(position = position_dodge(width = dodge_width)) +
  geom_errorbar(aes(ymin = ci_lower, ymax = ci_upper), width = 0.2, position = position_dodge(width = dodge_width)) +
  stat_pvalue_manual(data = plot_data %>% filter(with_treatment, is_significant), y.position = 'ci_upper', bracket.nudge.y = 0.002) +
  facet_wrap(~metric, ncol = 3,
             scales = 'free_y',
             labeller = labeller(metric = c('roc_auc' = "ROC AUC", 'balanced_accuracy_score' = "Balanced Accuracy"))) +
  ylab("Marginal performance gain odf SSPs") +
  xlab("Features") +
  scale_color_manual(values = c("Fitted with SSPs" = colors$contrast, "Fitted without SSPs" = colors$base)) +
  theme_ssp() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  theme(
    legend.position = c(0.34, 0.9),
    legend.box.background = element_rect(colour = "black"),
    legend.margin = margin(t = 0, r = 0.3, unit = "cm"),
    strip.background = element_blank(),
    strip.text = element_text(color = "black"),
  )

ggsave("out/3_predicting_mortality_with_ssps/added_value.pdf",
       add_value_plot, width = 8, height = 4.5, create.dir = TRUE)