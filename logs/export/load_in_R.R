# Load the export in R (geomorph)
library(geomorph)
d   <- "/content/drive/MyDrive/thelandmarkmaker_project/output/expert_n30/06_export_r/gross_only/ALL"                       # folder of this export
X   <- readland.tps(file.path(d, "mean.tps"), specID = "ID", readcurves = FALSE, warnmsg = FALSE)
sp  <- read.csv(file.path(d, "specimens.csv"), stringsAsFactors = FALSE)
stopifnot(identical(dimnames(X)[[3]], sp$id))          # same order
sl  <- as.matrix(read.csv(file.path(d, "sliders.csv")))  # before, slide, after
pr  <- read.csv(file.path(d, "pairs.csv"))
gpa <- gpagen(X, curves = sl, ProcD = FALSE)             # bending energy sliding
# Object symmetry (valve as one object): bilat.symmetry(gpa$coords, ind = sp$id,
#   object.sym = TRUE, land.pairs = as.matrix(pr))  - needs replicates or a mirrored copy.
# Measurement error with both replicates:
# R  <- readland.tps(file.path(d, "replicates.tps"), specID = "ID", warnmsg = FALSE)
# rp <- read.csv(file.path(d, "replicates.csv"))
# g2 <- gpagen(R, curves = sl)
# procD.lm(g2$coords ~ factor(rp$specimen), iter = 999)  # ME % from the mean squares
