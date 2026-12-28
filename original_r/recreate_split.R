# Reproduce the Week 4 R split. Run from the repository root.
d <- read.csv("data/train.csv")
outliers <- c(6,45,54,56,94,145,186,198,206,225,250,292,298,305,314,331,
  336,347,385,452,458,496,524,530,571,582,584,598,636,692,707,739,770,
  804,810,811,826,844,898,899,935,955,1047,1062,1069,1170,1171,1183,
  1191,1211,1231,1299,1314,1329,1347,1351,1387,1397,1424,1438,1460)
d <- d[!d$Id %in% outliers,]
set.seed(42)
rows <- sample(seq_len(nrow(d)), floor(.8*nrow(d)))
write.csv(data.frame(Id=d$Id, split=ifelse(seq_len(nrow(d)) %in% rows,
  "train","validation")), "results/historical_split.csv", row.names=FALSE)
