# Robotics – Autonomous Rover Sensor Fusion

## 1. Project Overview

This project focuses on developing a sensor fusion architecture for an autonomous rover using high-dimensional sensor data. The main objective is to combine information from multiple sensors, reduce data dimensionality, handle multicollinearity, and detect unusual observations using Mahalanobis distance.

The experiment uses simulated sensor data containing 80 observations and 500 features. PCA and Graphical Lasso are applied to analyse the data and evaluate a simulated dangerous observation (obstacle).

## 2. Data Fusion Architecture

The proposed architecture combines information from four different sensor types:

- **Camera:** Provides visual information through image pixels (Features 1–200).
- **LIDAR:** Provides distance and surrounding object information (Features 201–350).
- **IMU:** Provides movement, acceleration, and orientation information (Features 351–450).
- **Thermal Sensor:** Provides temperature-related information (Features 451–500).

### Architecture Workflow

1. **Sensor Data Simulation:** Generate an 80 × 500 sensor matrix with artificially correlated feature blocks.
2. **Data Standardization:** Standardize all sensor features so they are measured on a common scale.
3. **Principal Component Analysis (PCA):** Apply PCA to reduce dimensionality while preserving important information.
4. **Component Selection:** Select the first k principal components that capture at least 95% of the total variance.
5. **Graphical Lasso:** Estimate a regularized precision matrix using the original 500 features.
6. **Obstacle Generation:** Generate an artificial dangerous observation to represent an obstacle.
7. **Mahalanobis Distance Calculation:** Calculate the distance using both Graphical Lasso and the reduced PCA scores.
8. **Performance Comparison:** Compare the two distance metrics using a bar plot.

### Data Fusion Flow

Sensor Inputs → Data Standardization → PCA Dimensionality Reduction → Reduced Fused State Vector → Obstacle Evaluation

The Graphical Lasso branch separately estimates a regularized precision matrix from the original standardized sensor features.

## 3. Important Mathematical Formulas

### 3.1 Sample Covariance Matrix

S = (1 / (n - 1)) (X - X_bar)' (X - X_bar)

Where:
- X = Original data matrix.
- X_bar = Mean vector.
- n = Number of observations.
- S = Sample covariance matrix.

Since n = 80 and p = 500:

Rank(S) ≤ min(500, 79) = 79

Therefore, the 500 × 500 sample covariance matrix is singular because its maximum possible rank is only 79.

### 3.2 Multivariate Normal Likelihood

L(μ, Σ) = [1 / ((2π)^(p/2) |Σ|^(1/2))] × exp[-(1/2)(x - μ)' Σ^(-1) (x - μ)]

The inverse and determinant become problematic when the covariance matrix is singular. This makes ordinary covariance-based estimation unreliable.

### 3.3 PCA Transformation

Z = XW

Where:
- X = Standardized sensor data.
- W = Principal component loading matrix.
- Z = Reduced-dimensional sensor data.

PCA transforms the original 500 features into a smaller number of principal components while retaining as much variance as possible.

### 3.4 Graphical Lasso Optimization

Theta_hat = argmin [-log|Theta| + tr(S Theta) + lambda ||Theta||_1]

Subject to: Theta > 0

Where:
- Theta_hat = Estimated precision matrix.
- S = Sample covariance matrix.
- lambda = Regularization parameter controlling sparsity.
- ||Theta||_1 = L1 norm.

Graphical Lasso estimates a sparse and regularized precision matrix to handle high-dimensional data.

### 3.5 General Mahalanobis Distance

D(x) = sqrt((x - μ)' Sigma^(-1) (x - μ))

Where:
- x = Test observation.
- μ = Mean vector.
- Sigma = Covariance matrix.
- Sigma^(-1) = Inverse covariance matrix.

It measures how far an observation is from the mean while considering correlations between variables.

### 3.6 Graphical Lasso Mahalanobis Distance

D_GL = sqrt((x - μ)' Theta_hat (x - μ))

Where:
- Theta_hat = Regularized precision matrix estimated using Graphical Lasso.
- x = Dangerous test observation.
- μ = Mean of the original standardized sensor data.

### 3.7 PCA Mahalanobis Distance

D_PCA = sqrt((z - z_bar)' S_z^(-1) (z - z_bar))

Where:
- z = PCA scores of the obstacle observation.
- z_bar = Mean of the retained PCA scores.
- S_z = Covariance matrix of the reduced PCA scores.

## 4. Prototype Implementation

The experiment was implemented using R programming.

### Packages Used

- ggplot2: Used for creating visualizations and comparison plots.
- glasso: Used for Graphical Lasso precision matrix estimation.
- stats: Used for standardization, PCA, covariance calculation, and related statistical operations.

### Implementation Details

- Number of observations: 80
- Number of original features: 500
- Camera features: 200
- LIDAR features: 150
- IMU features: 100
- Thermal features: 50
- Standardization: Z-score standardization
- Dimensionality reduction: PCA
- Graphical Lasso regularization parameter (rho): 0.1
- Obstacle observation: Artificially generated test observation

## 5. Prototype Evaluation Results

The prototype was evaluated by calculating the Mahalanobis distance of a simulated dangerous observation using two different approaches.

### Results

| Evaluation Parameter | Result |
|---|---:|
| Number of observations | 80 |
| Original features | 500 |
| Retained PCA components | 10 |
| Variance captured | 95.01% |
| Graphical Lasso rho | 0.1 |
| Graphical Lasso Mahalanobis Distance | 24.75435 |
| PCA Mahalanobis Distance | 7.321777 |

### Interpretation of Results

PCA reduced the original 500 sensor features to 10 principal components while retaining 95.01% of the total variance. This demonstrates effective dimensionality reduction.

The Graphical Lasso approach produced a Mahalanobis distance of 24.75435, while the PCA approach produced a distance of 7.321777 for the simulated obstacle observation.

Both methods evaluate the obstacle in different feature spaces. Therefore, their numerical distance values should not be treated as directly equivalent. A fair comparison of detection performance would require evaluating normal and obstacle observations using a common detection criterion.

## 6. Visualizations

The following plots are generated by the R script:

1. **Scree Plot:** Displays the explained variance of individual principal components.
2. **Cumulative Explained Variance Plot:** Shows how many components are required to retain at least 95% of the total variance.
3. **Mahalanobis Distance Comparison Plot:** Displays the Graphical Lasso and PCA distance results.

## 7. Conclusion

This project demonstrates a high-dimensional sensor fusion approach for an autonomous rover. The simulated dataset contains 80 observations and 500 correlated sensor features. PCA was used to reduce the dimensionality to 10 components while retaining 95.01% of the total variance. Graphical Lasso was applied to estimate a regularized precision matrix and address the covariance estimation problem. Finally, Mahalanobis distances were calculated using both Graphical Lasso and PCA to evaluate an artificial obstacle observation.

The experiment demonstrates how dimensionality reduction and regularization can support the analysis of high-dimensional sensor data in robotics and autonomous systems.

## 8. Repository Structure

Lab3_Robotics_SensorFusion/

- PartB_Robotics_SensorFusion.R
- Scree_Plot.png
- Cumulative_Variance_Plot.png
- Mahalanobis_Comparison.png
- README.md

## 9. Technologies Used

- R Programming
- Principal Component Analysis (PCA)
- Graphical Lasso
- Mahalanobis Distance
- Statistical Data Analysis
- Data Visualization
