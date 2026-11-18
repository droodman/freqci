# R translation of the Stata lines
#
#   import delimited "https://epoch.ai/data/eci_benchmarks.csv", clear
#   egen _model_id = group(model), label
#   egen _benchmark_id = group(benchmark), label
#   constraint 1 [performance]`="Claude 3.5 Sonnet":_model_id'._model_id=1
#   constraint 2 [performance]`=            "GPT-5":_model_id'._model_id=2
#   fracreg probit performance ibn._*_id, het(ibn._benchmark_id) constr(1 2) nocons coll
#
# with a logit link, using glmx::hetglm, whose model is exactly fracreg's het() form:
#
#   E[y | x, z] = Lambda( (x'b + offset) / exp(z'g) )
#
# Three things have to be added to hetglm to match fracreg:
# 1. fractional y: R's binomial()$aic, which hetglm's objective uses, rounds y to 0/1, so the
#    family's aic is replaced by the Bernoulli quasi-log-likelihood (the gradient already uses y - mu);
# 2. the constraints: a coefficient fixed at a constant is a known term in the linear index, so the
#    two anchor columns leave the design and enter as an offset;
# 3. robust standard errors: hetglm's own sandwich() uses an expected-information bread, which for
#    weak models gives SEs up to 10% below Stata's; the observed Hessian (analytic, as in My ECI.py)
#    is used as the bread instead, which reproduces the Python/Stata SEs.
#
# Packages:  install.packages(c("glmx", "sandwich"))

library(glmx)
library(sandwich)

# project root: this script is in src/ (run interactively, the working directory is taken to be the root)
here <- if (interactive()) getwd() else dirname(dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)))))
df <- read.csv(file.path(here, "data", "eci_benchmarks.csv"))   # Epoch's processed data
df$model <- factor(df$model)
df$benchmark <- factor(df$benchmark)
models <- levels(df$model)
benchmarks <- levels(df$benchmark)

# ---------------------------------------------------------------------------- design
# ibn._*_id, nocons: full dummy sets for every model and every benchmark
M <- model.matrix(~ 0 + model, df)
B <- model.matrix(~ 0 + benchmark, df)
colnames(M) <- models
colnames(B) <- benchmarks

# constr(1 2): the anchors' columns become an offset. The values are arbitrary because results
# will be rescaled; 1 and 2 mesh with the starting values (lnsigma = 0), easing estimation.
fixed <- c("Claude 3.5 Sonnet" = 1, "GPT-5" = 2)
free_models <- setdiff(models, names(fixed))
off <- drop(M[, names(fixed)] %*% fixed)
Mfree <- M[, free_models]

fraclogit <- binomial("logit")
fraclogit$aic <- function(y, n, mu, wt, dev) -2 * sum(wt * (y * log(mu) + (1 - y) * log(1 - mu)))

# ---------------------------------------------------------------------------- fit
# mean equation: free model dummies + benchmark dummies, no constant; het(): benchmark dummies
t0 <- proc.time()
fit <- suppressWarnings(hetglm(performance ~ 0 + Mfree + B | B, data = df, offset = off, family = fraclogit))
cat("fit took", round((proc.time() - t0)[["elapsed"]], 2), "seconds; converged:", fit$converged, "; log-likelihood:", fit$loglik, "\n")

b <- coef(fit)
X <- cbind(Mfree, B)
Z <- B
y <- df$performance
k <- ncol(X)

# observed Hessian: with eta = (x'b + off)/exp(z'g),  d eta/db = x/sigma,  d eta/dg = -eta z,
# d2 eta/db dg' = -(x/sigma) z',  d2 eta/dg dg' = eta z z';  H = sum_i [-p(1-p) (d eta)(d eta)' + (y-p) d2 eta]
hessian <- function(th) {
  sigma <- exp(drop(Z %*% th[-(1:k)]))
  eta <- drop(X %*% th[1:k] + off) / sigma
  p <- plogis(eta)
  w <- p * (1 - p)
  r <- y - p
  Xs <- X / sigma
  D <- cbind(Xs, -eta * Z)
  H <- -crossprod(D * w, D)
  Hbg <- -crossprod(Xs * r, Z)
  H[1:k, -(1:k)] <- H[1:k, -(1:k)] + Hbg
  H[-(1:k), 1:k] <- H[-(1:k), 1:k] + t(Hbg)
  H[-(1:k), -(1:k)] <- H[-(1:k), -(1:k)] + crossprod(Z * (r * eta), Z)
  H
}
Hinv <- solve(-hessian(b))
V <- Hinv %*% crossprod(estfun(fit)) %*% Hinv     # robust (HC0) sandwich, Stata's default for fracreg

# ---------------------------------------------------------------------------- extract results
# the constrained coefficients at their fixed values with 0 variance, as in Stata's e(b) and e(V)
mean_cols <- paste0("Mfree", free_models)
myeci <- setNames(c(b[mean_cols], fixed), c(free_models, names(fixed)))[models]
myeci_se <- setNames(c(sqrt(diag(V)[seq_along(mean_cols)]), 0, 0), c(free_models, names(fixed)))[models]
z <- qnorm(1 - (1 - 0.90) / 2)   # 90% confidence interval
myeci_lo <- myeci - z * myeci_se
myeci_hi <- myeci + z * myeci_se

myedi <- -b[paste0("B", benchmarks)]                 # negate difficulties to follow the sign convention
names(myedi) <- benchmarks
# hetglm, like fracreg, divides by the scale parameters and parameterizes them in logs
myslope <- exp(-b[paste0("(scale)_B", benchmarks)])
names(myslope) <- benchmarks

# ---------------------------------------------------------------------------- rescale
lower_anchor <- myeci["Claude 3.5 Sonnet"]   # = 1 and 2 by construction
upper_anchor <- myeci["GPT-5"]
S <- (150 - 130) / (upper_anchor - lower_anchor)
rescale <- function(x) (x - lower_anchor) * S + 130
myeci <- rescale(myeci); myeci_lo <- rescale(myeci_lo); myeci_hi <- rescale(myeci_hi); myedi <- rescale(myedi)
myslope <- myslope / S

model_tbl <- data.frame(model = models, myeci = myeci, myeci_lo = myeci_lo, myeci_hi = myeci_hi, row.names = NULL)
bench_tbl <- data.frame(benchmark = benchmarks, myedi = myedi, myslope = myslope, row.names = NULL)
print(head(model_tbl[order(-model_tbl$myeci), ], 10), row.names = FALSE)

# ---------------------------------------------------------------------------- check against My ECI.py, if it has been run
py_file <- file.path(here, "output", "fraclogit", "model_tbl_epoch.csv")
if (file.exists(py_file)) {
  py <- read.csv(py_file)
  py_eci <- setNames(py$myeci, py$Model)[models]
  py_se <- setNames((py$myeci_hi - py$myeci_lo) / (2 * z), py$Model)[models]
  cat("vs My ECI.py: max |ECI difference| =", signif(max(abs(myeci - py_eci)), 2),
      "; max |SE difference| =", signif(max(abs(myeci_se * S - py_se)), 2), "\n")
}
