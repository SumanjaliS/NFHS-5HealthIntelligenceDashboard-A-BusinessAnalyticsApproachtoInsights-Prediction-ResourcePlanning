PROJECT TITLE: NFHS-5 Health Intelligence Dashboard

DESCRIPTION:
This project analyzes the National Family Health Survey (NFHS-5) dataset to understand variations in public health outcomes across Indian states. Using business analytics and machine learning, the system identifies important health patterns, compares states based on key indicators, predicts health trends, and provides actionable insights. The final output is an interactive dashboard that allows users to explore, compare, and forecast data effectively.

DATASET INFORMATION:
The dataset used belongs to NFHS-5 and contains indicators related to healthcare access, literacy, sanitation, maternal and child health, immunization, fertility, nutrition, and disease prevalence. The dataset required cleaning, formatting, and conversion before analysis due to missing values, symbols, and inconsistent formats.

PROBLEM STATEMENT:
Although the NFHS-5 dataset is comprehensive, analyzing it manually is difficult. There is no single system that compares health indicators, predicts outcomes, identifies high-risk areas, and provides visual insights. The project aims to fill this gap by developing a unified analytical platform.

PROJECT OBJECTIVES:

Clean and structure the dataset for analysis.

Perform exploratory data analysis to understand trends and variations.

Apply clustering techniques to group states based on similar health profiles.

Train and compare machine learning models to predict key health outcome indicators.

Implement a forecasting module to estimate future health trends and resource requirements.

Create an interactive dashboard to make insights easy to access and understand.

METHODOLOGY SUMMARY:

Data cleaning and preprocessing

Exploratory data analysis using statistical and visual techniques

Feature engineering and normalization

Clustering using K-Means and PCA

Machine learning model training and performance comparison (Linear Regression, Random Forest, Gradient Boosting)

Simple forecasting using regression-based simulation

Dashboard development using Streamlit

MODELS USED:

Linear Regression

Random Forest Regressor

Gradient Boosting Regressor

RESULT SUMMARY:
Random Forest and Gradient Boosting performed better than Linear Regression because the dataset contains non-linear relationships. Clustering helped identify groups of high-performing and low-performing states. Forecasting suggested that improving literacy, sanitation, healthcare insurance coverage, and hospital accessibility can positively influence future health outcomes.

FEATURES OF THE DASHBOARD:

Interactive visual exploration

State-wise comparison module

Adjustable number of clusters

Model performance comparison view

What-if simulation tool for policy impact

Forecasting graphs and trend analysis

TECHNOLOGIES USED:

Python

Pandas, NumPy

Matplotlib, Seaborn, Plotly

Scikit-learn

Streamlit

FUTURE ENHANCEMENTS:

Integration with NFHS-4 for comparison across years

Use of advanced forecasting models like SARIMA or Prophet

Integration of geospatial visualizations

Automated PDF report generation

CONCLUSION:
This dashboard transforms complex NFHS-5 data into understandable insights and supports data-driven decision-making in public health. It helps researchers, policymakers, and institutions identify health gaps, allocate resources more efficiently, and plan improvement strategies.