source("R/utils.R")


# Read  data ----------------------------------------------------------------
linear_effects <-
  read_analysis_results(ANALYSIS_DIRS$linear_effects) %>%
    mutate_stripped_modules() %>%
    mutate_modules_to_readable() %>%
    order_modules_by(desc = FALSE)

# Plot effects
dodge_width <- 0.7
linear_effects_plot <- ggplot(linear_effects, aes(y = effect, x = modules)) +
  geom_point(position = position_dodge(width = dodge_width), color = colors$contrast) +
  geom_errorbar(aes(ymin = ci_lower, ymax = ci_upper),
                position = position_dodge(width = dodge_width),
                width = 0.2, color = colors$contrast) +
  labs(y = "Average Effect of SSPs on Mortality with 95% CI", x = "Controls (Modules)") +
  geom_hline(yintercept = 0, linetype = "dashed") +
  theme_ssp() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

ggsave("out/2_effects_of_ssp_on_mortality/linear_effects.pdf",
       linear_effects_plot, width = 5, height = 5, create.dir = TRUE)


