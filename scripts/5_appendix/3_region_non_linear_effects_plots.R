library(arrow)
source("R/utils.R")

# Read data ----------------------------------------------------------------
non_linear_effects <- read_analysis_results(ANALYSIS_DIRS$region_non_linear_effects)

non_linear_effects_plot <- ggplot(non_linear_effects, aes(x = ssp * 100, y = effect)) +
  geom_line(color = "#1a80bb", linewidth = 1) +
  geom_ribbon(aes(ymin = lower_ci, ymax = upper_ci),
              fill = "#1a80bb", alpha = 0.2) +
  geom_hline(yintercept = 0, color = "black", linetype = "dashed", alpha = 0.7) +
  labs(
    x = "Subjective Survival Probability (SSP) in %",
    y = "Marginal Effect of SSP on Mortality",
  ) +
  theme_ssp() +
  facet_grid(~group) +
  add_legend(0.315, 0.93)

ggsave("out/5_appendix/region_non_linear_effects.pdf",
       non_linear_effects_plot, width = 10 / 1.09, height = 3 / 1.09, create.dir = TRUE)
