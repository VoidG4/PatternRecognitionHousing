California Housing Data Analysis - Pattern Recognition Project
==============================================================

This project focuses on housing price prediction using a California housing dataset.
It covers data preprocessing, visualization, and machine learning models including
Perceptron, Least Squares, and Multi-Layer Perceptron (MLP), all implemented in a
single script.

Project Structure
-----------------

pattern_recognition_project/     
 └── housing.csv     
├── pattern_recognition_project.py     
├── README.md    
└── documentation.pdf

- pattern_recognition_project.py → Contains all preprocessing, visualization, and ML model code.
- data/housing.csv → Dataset containing housing features and target variable (median_house_value).
- documentation.pdf → Optional detailed project report.

Dependencies
------------

Required Python libraries:

- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn

Install via pip:

pip install numpy pandas matplotlib seaborn scikit-learn

Usage
-----

1. Place the housing.csv file inside the data/ folder.
2. Run the project script:

python pattern_recognition_project.py

This script will:
- Fill missing values
- Encode categorical variables
- Normalize features and target
- Generate histograms, pairplots, and scatter plots
- Train and evaluate Perceptron, Least Squares, and MLP models using 10-fold cross-validation
- Print metrics: Mean Squared Error (MSE) and Mean Absolute Error (MAE)

Results (Summary)
-----------------

Model         | Train MSE | Train MAE | Test MSE | Test MAE
--------------|-----------|-----------|----------|---------
Perceptron    | ...       | ...       | ...      | ...
Least Squares | ...       | ...       | ...      | ...
MLP           | ...       | ...       | ...      | ...

The MLP generally achieves the best accuracy among all models.

Methods
-------

1. Data Preprocessing
   - Missing values in total_bedrooms replaced with median
   - One-hot encoding for ocean_proximity
   - Standardization of numeric features and target
   - Binary transformation of target for Perceptron

2. Visualization
   - Histograms for all features
   - Pairplots for feature interactions
   - 2D scatter plot of longitude vs latitude colored by median_house_value and shaped by ocean_proximity

3. Machine Learning Models
   - Perceptron → Simple linear model for binary classification
   - Least Squares → Linear regression using pseudo-inverse
   - MLP → Multi-layer neural network with ReLU activations and backpropagation

4. Evaluation
   - 10-fold cross-validation
   - Metrics: Mean Squared Error (MSE), Mean Absolute Error (MAE)

Conclusions
-----------

- MLP achieves the highest prediction accuracy for housing values
- Normalization and one-hot encoding were critical for model convergence
- The dataset provides rich features for predicting housing prices

Documentation
-------------

For a full project report, see documentation.pdf
