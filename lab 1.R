# ============================================================
# LAB TUTORIAL 3: ROBOTICS - AUTONOMOUS ROVER SENSOR FUSION
# Part B: R Deployment
# ============================================================

# 1. Install and load required packages

if (!require(ggplot2)) install.packages("ggplot2")
if (!require(glasso)) install.packages("glasso")

library(ggplot2)
library(glasso)

# 2. Simulate sensor data

set.seed(123)

n <- 80
p <- 500

# Generate latent sensor signals
camera_base <- rnorm(n)
lidar_base <- rnorm(n)
imu_base <- rnorm(n)
thermal_base <- rnorm(n)

# Create 500 sensor features with correlated blocks

sensor_data <- matrix(0, nrow = n, ncol = p)

# Camera features: 1-200
sensor_data[, 1:200] <- sapply(1:200, function(i) {
  camera_base + rnorm(n, 0, 0.2)
})

# LIDAR features: 201-350
sensor_data[, 201:350] <- sapply(1:150, function(i) {
  lidar_base + rnorm(n, 0, 0.3)
})

# IMU features: 351-450
sensor_data[, 351:450] <- sapply(1:100, function(i) {
  imu_base + rnorm(n, 0, 0.2)
})

# Thermal features: 451-500
sensor_data[, 451:500] <- sapply(1:50, function(i) {
  thermal_base + rnorm(n, 0, 0.3)
})

colnames(sensor_data) <- paste0("Feature_", 1:p)

cat("Original Data Dimensions:\n")
print(dim(sensor_data))


# 3. Standardize the sensor data

sensor_scaled <- scale(sensor_data)

cat("\nStandardized Data Dimensions:\n")
print(dim(sensor_scaled))


# 4. Apply Principal Component Analysis (PCA)

pca_result <- prcomp(
  sensor_scaled,
  center = TRUE,
  scale. = FALSE
)

# Calculate explained variance

explained_variance <- pca_result$sdev^2 /
  sum(pca_result$sdev^2)

cumulative_variance <- cumsum(explained_variance)

# Scree Plot

scree_data <- data.frame(
  Component = 1:length(explained_variance),
  Variance = explained_variance
)

ggplot(scree_data, aes(x = Component, y = Variance)) +
  geom_line() +
  geom_point() +
  labs(
    title = "Scree Plot of PCA",
    x = "Principal Components",
    y = "Explained Variance"
  ) +
  theme_minimal()

# Cumulative variance plot

cumulative_data <- data.frame(
  Component = 1:length(cumulative_variance),
  Cumulative_Variance = cumulative_variance
)

ggplot(cumulative_data,
       aes(x = Component, y = Cumulative_Variance)) +
  geom_line() +
  geom_point() +
  geom_hline(yintercept = 0.95,
             linetype = "dashed",
             color = "red") +
  labs(
    title = "Cumulative Explained Variance",
    x = "Number of Components",
    y = "Cumulative Variance"
  ) +
  theme_minimal()


# 5. Select components capturing 95% variance

k <- which(cumulative_variance >= 0.95)[1]

cat("\nNumber of Principal Components Selected:\n")
print(k)

cat("\nVariance Captured:\n")
print(round(cumulative_variance[k] * 100, 2))

# Project data onto the first k principal components

pca_scores <- pca_result$x[, 1:k]

cat("\nReduced Data Dimensions:\n")
print(dim(pca_scores))


# 6. Apply Graphical Lasso on original 500 features

cov_matrix <- cov(sensor_scaled)

# Regularization parameter
rho_value <- 0.1

glasso_result <- glasso(
  cov_matrix,
  rho = rho_value
)

# Extract estimated precision matrix

precision_matrix <- glasso_result$wi


# 7. Generate a dangerous test observation

set.seed(456)

obstacle <- as.numeric(sensor_scaled[1, ]) +
  rnorm(p, mean = 3, sd = 0.5)

# Mean of original standardized sensor data

sensor_mean <- colMeans(sensor_scaled)


# 8. Calculate Graphical Lasso Mahalanobis Distance

difference_original <- obstacle - sensor_mean

distance_gl <- sqrt(
  as.numeric(
    t(difference_original) %*%
      precision_matrix %*%
      difference_original
  )
)

cat("\nGraphical Lasso Mahalanobis Distance:\n")
print(distance_gl)


# 9. Calculate PCA Mahalanobis Distance

# Project obstacle into PCA space

obstacle_matrix <- matrix(
  obstacle,
  nrow = 1,
  dimnames = list(NULL, colnames(sensor_data))
)

obstacle_pca <- predict(
  pca_result,
  newdata = obstacle_matrix
)

obstacle_scores <- obstacle_pca[1, 1:k]

# Mean and covariance of reduced PCA scores

pca_mean <- colMeans(pca_scores)
pca_cov <- cov(pca_scores)

# Calculate PCA Mahalanobis Distance

difference_pca <- obstacle_scores - pca_mean

distance_pca <- sqrt(
  as.numeric(
    t(difference_pca) %*%
      solve(pca_cov) %*%
      difference_pca
  )
)

cat("\nPCA Mahalanobis Distance:\n")
print(distance_pca)


# 10. Compare both Mahalanobis distances

distance_comparison <- data.frame(
  Method = c("Graphical Lasso", "PCA"),
  Distance = c(distance_gl, distance_pca)
)

print(distance_comparison)

# Bar Plot Comparison

ggplot(distance_comparison,
       aes(x = Method, y = Distance, fill = Method)) +
  geom_bar(stat = "identity", width = 0.5) +
  geom_text(
    aes(label = round(Distance, 4)),
    vjust = -0.5
  ) +
  labs(
    title = "Comparison of Mahalanobis Distances",
    x = "Method",
    y = "Mahalanobis Distance"
  ) +
  theme_minimal() +
  theme(legend.position = "none")


# 11. Final summary

cat("\n========== FINAL RESULTS ==========\n")

cat("Number of Observations:", n, "\n")
cat("Original Features:", p, "\n")
cat("Selected PCA Components:", k, "\n")

cat("Variance Captured:",
    round(cumulative_variance[k] * 100, 2), "%\n")

cat("Graphical Lasso Distance:",
    round(distance_gl, 4), "\n")

cat("PCA Distance:",
    round(distance_pca, 4), "\n")

cat("Graphical Lasso Rho:", rho_value, "\n")

cat("===================================\n")