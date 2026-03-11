library(rstatix)
source("R/utils.R")

# Read data  ----------------------------------------------------------------
information_substitution <-
  read_analysis_results('information_substitution') %>%
    mutate_stripped_modules() %>%
    mutate_modules_to_readable() %>%
    convert_as_factor(modules, run) %>%
    mutate_at('modules', ~fct_relevel(.x, 'Baseline')) %>%
    pivot_longer(cols = balanced_accuracy:roc_auc, values_to = 'value', names_to = 'metric')


# Run regressions  ----------------------------------------------------------------
BONFERRONI_ADJUSTED_LEVEL <- 1 - 0.05 / 16
performance_ols <- information_substitution %>%
  group_by(metric) %>%
  group_modify(~{
    lm(value ~ modules + run + 1, data = .x) %>%
      broom::tidy(conf.int = TRUE, conf.level = BONFERRONI_ADJUSTED_LEVEL) %>%
      mutate(
        intercept = estimate[term == "(Intercept)"][1],
        intercept_lower = conf.low[term == "(Intercept)"][1],
        intercept_upper = conf.high[term == "(Intercept)"][1]
      )
  }, .drop = TRUE) %>%
  filter(grepl("^modules", term)) %>%
  mutate(
    coeff = str_replace(term, "^modules", ""),
    coeff = convert_as_factor(coeff)
  )


dodge_width <- 0.3
color <- '#1a80bb'
information_substitution_plot <-
  performance_ols %>%
    mutate_at(vars(estimate, conf.low, conf.high), ~. + intercept) %>%
    order_factor_by(at = coeff, by = estimate, desc = FALSE) %>%
    ggplot(aes(x = coeff, y = estimate)) +
    geom_rect(
      aes(xmin = -Inf, xmax = Inf, ymin = intercept_lower, ymax = intercept_upper),
      inherit.aes = FALSE, alpha = 0.02
    ) +
    geom_hline(aes(yintercept = intercept), linetype = "dashed") +
    geom_point(position = position_dodge(width = dodge_width), color = color) +
    geom_errorbar(
      aes(ymin = conf.low, ymax = conf.high),
      color = color,
      position = position_dodge(width = dodge_width),
      width = 0.2
    ) +
    facet_wrap(~metric, ncol = 2, scales = "free",
               labeller = labeller(metric = c('roc_auc' = "ROC AUC",
                                              'balanced_accuracy' = "Balanced Accuracy"))) +
    ylab("Performance") +
    xlab("Features") +
    theme_ssp() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
    theme(
      legend.position = c(0.24, 0.9),
      legend.box.background = element_rect(colour = "black"),
      legend.margin = margin(t = -0.2, r = 0.3, unit = "cm"),
      strip.background = element_blank(),
      strip.text = element_text(color = "black"),
    )

ggsave("out/3_predicting_mortality_with_ssps/information_substitution.pdf", information_substitution_plot,
       width = 8, height = 4.5, create.dir = TRUE)