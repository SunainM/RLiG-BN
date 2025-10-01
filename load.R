install.packages("bnlearn")   # once
library(bnlearn)
data("asia")        # factors: yes/no
nrow(asia); str(asia)   # quick check
# Model string for the standard ASIA DAG:
ms <- "[A][S][T|A][L|S][B|S][D|B:E][E|T:L][X|E]"
dag <- model2network(ms)
# Fit parameters (MLE) on the small built-in data:
fit <- bn.fit(dag, data = asia, method = "mle")

# Simulate N samples from the fitted BN:
set.seed(42)
asia_big <- rbn(fit, n = 10000)

# Save to CSV:
write.csv(asia_big, "asia_10000.csv", row.names = FALSE)
