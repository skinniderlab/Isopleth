# Fit a statistical model to identify significant isotopologue-level
# labelling events.
setwd("Isopleth")
library(tidyverse)
library(readxl)
library(limma)

# note: placeholder path names
# (intensity files are too large to commit to GitHub)
autopeak_dir = "PATH/TO/AUTOPEAK/EXCEL/FILES"
sample_meta_file = "YOUR/METADATA" # contains sample_name, tracer and tissue
labelling_file = "data/preprocessing_inputs/labelling_matrix.csv.gz"

# read all datasets
input_files = list.files(autopeak_dir, pattern = "\\.xlsx$", full.names = TRUE)
dats = map(input_files, ~ read_excel(.x, sheet = 5))
peak_meta = dats[[1]] %>%
  dplyr::select(groupId:isotopeLabel) %>%
  mutate(peakId = as.character(row_number()))
mats = map(dats, ~ dplyr::select(.x, -(groupId:isotopeLabel)) %>%
    as.matrix() %>%
             set_rownames(peak_meta$peakId))
mat = do.call(cbind, mats)

# setup sample metadata and retain samples used by the final model
sample_meta = readRDS(sample_meta_file) %>%
  mutate(tracer = ifelse(grepl("^ctrl|^control", tracer, ignore.case = TRUE),
                         "ctrl", tracer),
         tracer = factor(tracer,
                         levels = c("ctrl", setdiff(unique(tracer), "ctrl"))))
mat = mat[, sample_meta$sample_name]

# fit limma model with tissue as a covariate
design = model.matrix(~ tracer + tissue, sample_meta)
fit = lmFit(mat, design) %>% eBayes()
tracer_terms = colnames(design)[grepl("^tracer", colnames(design))]
dat = map_dfr(tracer_terms, ~ topTable(fit, coef = .x, number = Inf) %>%
    rownames_to_column("peakId") %>%
                mutate(term = gsub("^tracer", "", .x))) %>%
  dplyr::rename(p.value = P.Value) %>%
  left_join(peak_meta, by = "peakId")

# replace p-values with one-sided p-values
dat = dat %>%
  mutate(p.value.os = p.value / 2,
         p.value.os = ifelse(logFC < 0, 1 - p.value.os, p.value.os))

# FDR correction and binarization
dat = dat %>%
  mutate(p.adj.os = p.adjust(p.value.os, method = "bonferroni"),
         binary_call = p.adj.os <= 0.01)

# clean up tracer names and isotope labels
tracer_names = c(
  "Ace" = "Acetate", "Arg" = "Arginine", "Cys" = "Cysteine",
  "Fruc" = "Fructose", "glc" = "Glucose", "gln" = "Glutamine",
  "Gly" = "GLycine", "His" = "Histidine", "Ile" = "Isoleucine",
  "Ino" = "Inosine", "Leu" = "Leucine", "Lin" = "Linoleic acid",
  "Lys" = "Lysine", "Met" = "Methionine", "meval" = "Mevalonate",
  "oleat" = "Oleate", "palmt" = "Palmitate", "Vpan" = "Pantothenate",
  "phe" = "Phenylalanine", "Pro" = "Proline", "Vrib" = "Riboflavin",
  "Ser" = "Serine", "Tau" = "Taurine", "Vthia" = "Thiamine",
  "Thr" = "Threonine", "Trp" = "Tryptophan", "Uri" = "Uridine",
  "Val" = "Valine"
)
dat = dat %>%
  mutate(label = gsub("C13-label-", "13C", isotopeLabel) %>%
           replace(. == "C12 PARENT", "Parent"),
         tracer = factor(tracer_names[term], levels = tracer_names))

# convert to wide
wide = dat %>%
  filter(groupId <= 8277) %>%
  dplyr::select(groupId, tracer, label, binary_call) %>%
  mutate(tracer_label = paste(tracer, label)) %>%
  dplyr::select(-tracer, -label) %>%
  pivot_wider(names_from = tracer_label, values_from = binary_call) %>%
  dplyr::select(-ends_with("Parent")) %>%
  mutate(across(-groupId, ~ replace_na(as.integer(.x), 0L))) %>%
  dplyr::rename(peak_id = groupId)
write.csv(wide, gzfile(labelling_file), row.names = FALSE, quote = FALSE)
