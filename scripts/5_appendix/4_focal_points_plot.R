source("R/utils.R")


# Read data ----------------------------------------------------------------
focal_points <-
  read_analysis_results(ANALYSIS_DIRS$focal)

focal_points_plot <- ggplot(focal_points, aes(x = ssp * 100, y = effect)) +
  geom_line(color = "#1a80bb", linewidth = 1) +
  geom_ribbon(aes(ymin = lower_ci, ymax = upper_ci),
              fill = "#1a80bb", alpha = 0.2) +
  geom_hline(yintercept = 0, color = "black", linetype = "dashed", alpha = 0.7) +
  labs(
    x = "Subjective Survival Probability (SSP) in %",
    y = "Marginal Effect of SSP on Mortality with 95% CI",
  ) +
  theme_ssp()

ggsave("out/5_appendix/focal_points.pdf", focal_points_plot, width = 6, height = 4, create.dir = TRUE)
