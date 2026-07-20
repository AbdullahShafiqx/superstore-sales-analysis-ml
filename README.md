# 🚀 Superstore Sales Analysis & Gradient Boosting Machine Learning

[![Python Version](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![ML Framework](https://img.shields.io/badge/ML%20Framework-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![Data Processing](https://img.shields.io/badge/Data%20Libs-Pandas%20%7C%20Numpy%20%7C%20Seaborn-green.svg)](https://pandas.pydata.org/)
[![Project Type](https://img.shields.io/badge/Task-Regression%20%26%20EDA-brightgreen.svg)]()

An advanced end-to-end data analytics and predictive modeling project that investigates consumer transaction patterns in the **Sample - Superstore** dataset. This project leverages exploratory data analysis (EDA), multi-dimensional visualizations, feature engineering, and hyperparameter-tuned **Gradient Boosting Regressors** to predict business outcomes (specifically **Sales** and **Profit**).

---

## 📖 Table of Contents
1. [Abstract & Executive Summary](#-abstract--executive-summary)
2. [Dataset Overview](#-dataset-overview)
3. [Exploratory Data Analysis (EDA)](#-exploratory-data-analysis-eda)
4. [Methodology & Feature Engineering](#-methodology--feature-engineering)
5. [Model Architecture & Hyperparameter Tuning](#-model-architecture--hyperparameter-tuning)
6. [Results & Model Performance](#-results--model-performance)
7. [Bias-Variance & Model Capacity Analysis](#-bias-variance--model-capacity-analysis)
8. [The Math Behind Gradient Boosting](#-the-math-behind-gradient-boosting)
9. [Project Repository Structure](#-project-repository-structure)
10. [Setup & Replication Guide](#-setup--replication-guide)

---

## 📝 Abstract & Executive Summary
Predicting retail sales and profitability is a key driver for business optimization, helping organizations adjust pricing strategies, manage inventory, and target promotions. This project analyzes approximately 10,000 transaction records containing furniture, office supplies, and technology sales across different customer segments and geographic regions.

Using a systematic pipeline, we inspect distributions, engineer shipping speed insights, and structure data for machine learning. We train separate, tuned **Gradient Boosting Regressor** models to forecast **Sales** and **Profit**. A significant focus of this project is correcting overfitting: we contrast capacity-only tuning with regularization methods (such as subsampling and min-samples-per-leaf restrictions) and analyze the generalization gap through varying hyperparameter ranges.

---

## 📊 Dataset Overview
The dataset used is the popular `Sample - Superstore.csv` containing:
*   **Dimensions**: 9,994 entries, 21 columns.
*   **Numerical Features**: `Sales`, `Quantity`, `Discount`, `Profit`.
*   **Categorical Features**: `Ship Mode`, `Segment`, `Country`, `City`, `State`, `Region`, `Category`, `Sub-Category`.
*   **Order Details**: `Order ID`, `Order Date`, `Ship Date`, `Customer Name`, `Product Name`.

---

## 🔍 Exploratory Data Analysis (EDA)
Our EDA workflow systematically translates raw tabular records into structural business insights:
- **Null Value Integrity**: Checked for missing entries; confirmed the dataset is 100% complete with no missing values.
- **Geographic and Product Distributions**: Identified most profitable categories (Technology/Office Supplies), best-selling sub-categories (Phones & Chairs), and high-frequency purchasing hubs (New York City, Los Angeles).
- **Correlation Profiling**: Generated a Pearson correlation heat-map of numerical features (`Sales`, `Quantity`, `Discount`, `Profit`) to reveal immediate bivariate patterns:
  - Strong positive correlation between `Sales` and `Profit`.
  - Negative correlation between `Discount` and `Profit`, signifying the cost of aggressive markdown campaigns.
- **Advanced Visualizations**:
  - **Violin Plots**: Extracted the shape and density estimation of Profit across main Categories.
  - **KDE Plots**: Estimated smoothed probability density functions of Sales across corporate/consumer Segments.
  - **3D Scatter Plots**: Highlighted the complex tri-variate relationship of Sales vs. Profit vs. Discount.

---

## ⚙️ Methodology & Feature Engineering

### 1. Feature Engineering
We engineered a new feature representing delivery latency:
$$\text{Ship\_Time} = \text{Ship Date} - \text{Order Date} \text{ (in days)}$$
This captures operational latency, helping the model learn representation patterns related to shipping delays and customer satisfaction.

### 2. Preprocessing
To maximize regression accuracy while preserving signal and avoiding the curse of dimensionality:
*   **Dropped ID labels**: `Row ID`, `Order ID`, `Customer ID`, `Customer Name`, `Product ID`, `Product Name`, `Postal Code`, `Order Date`, `Ship Date`, `City`, and `Country` were removed to prevent data leakage and overfitting.
*   **One-Hot Encoding**: Applied to categorical features (`Ship Mode`, `Segment`, `Category`, `Sub-Category`, `Region`) using `drop_first=True` to bypass the dummy variable trap.
*   **Data Splitting**: Split into 80% training / 20% testing sets using a stable random seed (`random_state=42`) to maintain comparative validity.

---

## 🛠️ Model Architecture & Hyperparameter Tuning

Instead of basic linear models, we used the **Gradient Boosting Regressor** to discover complex, non-linear relationships.

### Regularization vs. Overfitting
Initially, basic grid searches focused only on model *capacity* parameters (`n_estimators`, `max_depth`, `learning_rate`). However, capacity-only tuning often results in a massive gap between training and testing performance because it lacks regularization constraint. 

To address this, we executed an improved Grid Search (`GridSearchCV`) matching capacity with strong regularization parameters:
*   `subsample`: Fraction of samples used for fitting individual base learners (adds stochasticity).
*   `min_samples_leaf`: Minimum number of samples required to be at a leaf node (smooths tree predictions).

### Optimized Tuning Parameters

| Model | `n_estimators` | `learning_rate` | `max_depth` | `subsample` | `min_samples_leaf` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Sales** | 100 | 0.05 | 5 | 0.7 | 10 |
| **Profit** | 100 | 0.05 | 3 | 0.7 | 10 |

---

## 📈 Results & Model Performance

The tuned models are evaluated on the unseen test set (20% partition):

| Metric | Sales Model | Profit Model |
| :--- | :---: | :---: |
| **Train $R2$** | 0.477 | 0.579 |
| **Test $R^2$** | 0.178 | 0.115 |
| **Root Mean Squared Error (RMSE)** | 677.50 | 298.99 |
| **Mean Absolute Error (MAE)** | 201.45 | 66.24 |
| **Mean Squared Error (MSE)** | 459,004.13 | 89,398.24 |
| **Explained Variance Score** | 17.9% | 12.0% |

### Key Observations
*   **Predictors**: Product categories, operational delays, and discount levels hold significant regression coefficients/feature importances.
*   **Retail Dynamics**: High variances in transactional values (e.g., massive bulk corporate technology orders vs small individual purchases) make predictions challenging, resulting in moderate $R^2$ scores.

---

## ⚖️ Bias-Variance & Model Capacity Analysis

To analyze how representation limits affect generalization, we conducted a capacity experiment. Holding tree count (`n_estimators=100`) and learning rate constant (`learning_rate=0.05`), we trained models across a range of `max_depth` parameters:

```
max_depth=2: Train R2=0.465  Test R2=0.191  Gap=0.275
max_depth=3: Train R2=0.726  Test R2=0.172  Gap=0.554
max_depth=4: Train R2=0.844  Test R2=0.180  Gap=0.664
max_depth=5: Train R2=0.890  Test R2=0.155  Gap=0.735
max_depth=6: Train R2=0.925  Test R2=0.141  Gap=0.784
max_depth=8: Train R2=0.970  Test R2=0.098  Gap=0.872
```

### Visualizing the Gap
At low tree depths (`max_depth=2`), the model is moderately generalized. As capacity (`max_depth`) scales upward, the training $R^2$ surges towards 0.970, while the test $R^2$ falls down to 0.098. This reveals that the model begins memorizing high-frequency noise instead of projecting core buyer behavior.

---

## 🧮 The Math Behind Gradient Boosting

Gradient Boosting builds a sequence of shallow regression trees to minimize a global loss function:

$$L(y, F(x)) = \frac{1}{2} (y - F(x))^2$$

The algorithm proceeds as follows:

1. **Initialization**: Initialize with a constant value (typically the mean of the training labels):
   $$F_0(x) = \arg\min_{\gamma} \sum_{i=1}^{N} L(y_i, \gamma)$$

2. **Sequential Iteration**: For each tree $m = 1, \dots, M$:
   * Compute the pseudo-residuals (negative gradient of the loss):
     $$r_{im} = -\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right]_{F(x)=F_{m-1}(x)} = y_i - F_{m-1}(x_i)$$
   * Fit a base regression tree $h_m(x)$ to the pseudo-residuals $r_{im}$.
   * Compute the optimal leaf values $\gamma_{jm}$ for each leaf region $R_{jm}$ in tree $h_m$.
   * Update the ensemble model with a shrinkage parameter (learning rate $\eta$):
     $$F_m(x) = F_{m-1}(x) + \eta \sum_{j} \gamma_{jm} I(x \in R_{jm})$$

This stepwise approach forces each subsequent tree to target outliers and errors left uncaptured by prior trees.

---

## 📁 Project Repository Structure
This repository contains the following core assets:
*   📂 `.git/`: Version control settings and configurations.
*   📄 `Sample - Superstore.csv`: Raw transactional dataset.
*   📄 `ML Abdullah Shafiq Project.docx`: Structured academic/technical project overview and write-up.
*   📓 `Superstore_Sales_Data_Analysis.ipynb`: Initial modeling notebook containing early iterations.
*   📓 `Superstore_Sales_Data_Analysis_FIXED.ipynb`: Intermediate draft detailing data adjustments.
*   📓 `superstore-sales-data-analysis-fixed-v2.ipynb`: Testing grounds for enhanced visualizations.
*   📓 `superstore-sales-data-analysis-fixed-v3.ipynb`: **Primary Project Notebook** featuring finalized feature engineering, optimized regularization grid searches, bias-variance analysis, and graphs.
*   📄 `README.md`: This comprehensive overview.

---

## 🛫 Setup & Replication Guide

### Prerequisites
Ensure you have Python 3.8+ installed along with the following packages:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Execution
1. Clone the repository:
   ```bash
   git clone https://github.com/AbdullahShafiqx/superstore-sales-analysis-ml.git
   ```
2. Navigate into the project folder:
   ```bash
   cd superstore-sales-analysis-ml
   ```
3. Boot up Jupyter Notebook or JupyterLab:
   ```bash
   jupyter notebook
   ```
4. Open and execute `superstore-sales-data-analysis-fixed-v3.ipynb` to run all cells, calculate metrics, and view the visualization outputs!

---

Developed with ❤️ by **Abdullah Shafiq** (L1F22BSCS0583) | Spring 2025 AI Lab Project
