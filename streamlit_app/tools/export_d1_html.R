# ============================================================
# Export the fixed (non-interactive) HTML text of the Data 1 tab from the R files,
# so the Streamlit app shows exactly the same text without needing R.
# Run from the project folder (the one with app.R):
#     LC_ALL=C.UTF-8 Rscript streamlit_app/tools/export_d1_html.R
# Writes streamlit_app/cache/d1_html.json
# Plots inside the scene pages are written as <!--PLOT:name--> markers.
# ============================================================
suppressPackageStartupMessages({ library(shiny); library(ggplot2); library(jsonlite) })

D1_DIR <- "pre_final_final"
for (f in c("analysis.R", "helpers.R", "scene.R", "scene_ui.R", "scene_v8_plots.R", "scene_v8_ui.R", "ui_parts.R")) {
  source(file.path(D1_DIR, "R", f), local = TRUE, encoding = "UTF-8")
}
res <- relabel(load_results(D1_DIR))
E <- res$EMO
EPAL <- emo_en(c("로맨틱" = "#D4537E", "신남" = "#E24B4A", "자신감" = "#EF9F27", "희망" = "#1D9E75",
                 "비탄" = "#185FA5", "슬픔" = "#7F77DD", "생각에 잠김·그리움" = "#639922",
                 "평온" = "#85B7EB", "몽환" = "#AFA9EC", "진심" = "#BA7517", "행복" = "#F0997B",
                 "쾌활" = "#97C459", "흥분" = "#D85A30", "분노" = "#A32D2D", "공격적" = "#5F5E5A",
                 "불안" = "#0F6E56", "비관" = "#888780", "우울" = "#534AB7"))
EPAL <- EPAL[names(EPAL) %in% E]
if (length(miss <- setdiff(E, names(EPAL)))) EPAL[miss] <- "#9A9992"

# plots become markers
v8_plot <- function(id) HTML(sprintf("<!--PLOT:%s-->", id))
h <- function(x) as.character(x)

out <- list(
  sc_intro = h(sc_ui_intro()), sc_4 = h(sc_ui_4()), sc_5 = h(sc_ui_5()), sc_6 = h(sc_ui_6()), sc_apx = h(sc_ui_apx()),
  sc_a1_table = h(sc_a1_table()),
  tag_legend = h(tag_legend()),
  emo_steps = h(step_cards(EMO_STEPS)), sc_steps = h(step_cards(SC_STEPS, "sc")),
  fix_cards = h(fix_cards(res$corr$max_rep$n)),
  dict_cards = h(dict_cards(res$dict, EPAL)),
  scene_cards = h(scene_cards(SC$cats)),
  sc_diff = SC_DIFF,
  v8_css = V8_CSS,
  v8_h = as.list(V8_H),
  sc_repeat = SC_REPEAT,
  epal = as.list(EPAL)
)
writeLines(toJSON(out, auto_unbox = TRUE, pretty = FALSE), "streamlit_app/cache/d1_html.json", useBytes = TRUE)
cat("wrote streamlit_app/cache/d1_html.json\n")
