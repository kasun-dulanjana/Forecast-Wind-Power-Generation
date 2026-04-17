# Wind Power Forecasting

A big data and deep learning project that forecasts wind turbine power output one hour 
ahead using historical sensor data — supporting smarter renewable energy management 
and grid stability.

---

## Research Question

Can machine learning and deep learning models accurately predict short-term wind 
power generation using historical turbine data?

---

## Goal

To develop predictive models that estimate wind turbine power generation one hour 
ahead using historical turbine sensor data, comparing machine learning and deep 
learning approaches to identify the most effective method.

---

## Problem & Importance

Wind energy is a key renewable source, but its variability makes it difficult for 
grid operators to balance supply and demand. Accurate short-term forecasting helps 
energy providers reduce uncertainty, improve electricity distribution, and support 
greater adoption of clean energy.

---

## Dataset

**Source:** [Wind Power Forecasting – Kaggle](https://www.kaggle.com/datasets/theforcecoder/wind-power-forecasting/data?select=Turbine_Data.csv)

- Total records: 47,435 with 22 features
- Data from a single wind turbine with operational and environmental sensor readings
- Target variable: `ActivePower`
- Key features: `WindSpeed`, `WindDirection`, `RotorRPM`, `AmbientTemperature`, 
  `BearboxOilTemperature`, `GeneratorWinding1Temperature`, 
  `GeneratorWinding2Temperature`, `Blade1PitchAngle`, `Blade2PitchAngle`, 
  `Blade3PitchAngle`

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.x-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-DeepLearning-red)
![Keras](https://img.shields.io/badge/Keras-LSTM-darkred)
![Pandas](https://img.shields.io/badge/Pandas-Data-lightgrey)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Viz-yellow)

- Python, pandas, NumPy
- scikit-learn (Random Forest Regressor)
- TensorFlow / Keras (LSTM neural network)
- Matplotlib, Seaborn

---

## Project Pipeline

### 1. Exploratory Data Analysis (EDA)
- Analysis of operational sensor readings over time
- Identification of key features influencing power output
- Temporal pattern analysis for time-series forecasting

### 2. Data Preprocessing
- Missing values filled using linear interpolation
- Highly correlated features (3 blade pitch angles) merged into a single 
  representative feature to reduce redundancy
- MinMax scaling applied for normalization
- Time-series sequences created with a window size of 12

### 3. Train / Validation / Test Split
| Split | Proportion |
|---|---|
| Training | 70% |
| Validation | 15% |
| Test | 15% |

### 4. Model Design

#### Machine Learning Baseline — Random Forest Regressor
- Robust, widely used regression baseline
- Captures non-linear feature relationships without temporal structure

#### Deep Learning Model — LSTM Neural Network
- Two stacked LSTM layers (64 and 32 units) to capture temporal dependencies
- Dropout layers for regularization
- Two Dense layers (16 units and 1 unit) for final prediction
- Loss function: Mean Squared Error (MSE)
- Optimizer: Adam (learning rate: 0.001)
- Activation: ReLU in dense layers

### 5. Hyperparameters
| Parameter | Value |
|---|---|
| Learning rate | 0.001 |
| Batch size | 32 |
| Epochs | 50 |
| Window size | 12 |

---

## Key Findings

- **LSTM** achieved lower prediction errors and a higher R² score than Random Forest, 
  confirming the value of modelling time dependencies in sequential turbine data
- **Random Forest** served as a strong and interpretable baseline but lacked the 
  ability to capture temporal patterns across time steps
- MinMax scaling and sequence windowing were critical preprocessing steps for 
  effective LSTM training
- Training vs. validation loss curves confirmed the model generalised well without 
  significant overfitting