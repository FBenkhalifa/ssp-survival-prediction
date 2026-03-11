suppressPackageStartupMessages(library(rstatix))
source("R/utils.R")


# Read data ----------------------------------------------------------------
region_effects <- read_analysis_results('region_effects') %>%
  mutate_stripped_modules() %>%
  mutate_modules_to_readable() %>%
  convert_as_factor(term, modules) %>%
  order_factor_by(term, effect)

pos <- position_dodge(width = 0.7)
region_effects_plot <- region_effects %>%
  ggplot(aes(x = term, y = effect, colour = modules)) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  geom_errorbar(aes(ymin = ci_lower, ymax = ci_upper),
                position = pos, width = 0.2, linewidth = 0.6) +
  geom_point(position = pos, size = 2) +
  scale_color_manual(values = c(All = "#1a80bb", 'Physical Health' = "#b8b8b8")) +
  labs(x = "Region",
       y = "Region Effect on Mortality with 95% CI") +
  theme_ssp() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  add_legend(0.215, 0.91)

region_effects_plot <- region_effects %>%
  filter(modules == "All") %>%
  ggplot(aes(x = term, y = effect, colour = modules)) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  geom_errorbar(aes(ymin = ci_lower, ymax = ci_upper),
                position = pos, width = 0.2, linewidth = 0.6) +
  geom_point(position = pos, size = 2) +
  scale_color_manual(values = c(All = "#1a80bb", 'Physical Health' = "#b8b8b8")) +
  labs(y = "Region Effect on Mortality with 95% CI") +
  theme_ssp() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1),
        axis.title.x = element_blank())

ggsave("out/5_appendix/region_effects.pdf",
       region_effects_plot, width = 4.5, height = 4.5, create.dir = TRUE)