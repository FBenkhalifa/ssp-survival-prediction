source("R/utils.R")

# Read data ----------------------------------------------------------------
non_linear_effects <- read_analysis_results(ANALYSIS_DIRS$non_linear_effects)

non_linear_effects_plot <- ggplot(non_linear_effects, aes(x = ssp * 100, y = effect)) +
  geom_line(color = "#1a80bb", linewidth = 1) +
  geom_ribbon(aes(ymin = lower_ci, ymax = upper_ci),
              fill = "#1a80bb", alpha = 0.2) +
  geom_hline(yintercept = 0, color = "black", linetype = "dashed", alpha = 0.7) +
  labs(
    x = "Subjective Survival Probability (SSP) in %",
    y = "Marginal Effect of SSP on Mortality with 95% CI",
  ) +
  theme_ssp()

ggsave("out/2_effects_of_ssp_on_mortality/non_linear_effects.pdf",
       non_linear_effects_plot, width = 6, height = 4, create.dir = TRUE)
