# 🌾 Crop Recommendation System

A machine learning-based system that recommends the most suitable crop based on soil nutrients and environmental conditions.

## 📋 Overview

This project implements multiple supervised machine learning algorithms to predict the optimal crop for given soil parameters. The system helps farmers make data-driven decisions about which crop to plant based on their soil conditions.

### Key Features
- ✅ Predicts 22 different crops
- ✅ Takes 7 soil & environmental parameters
- ✅ Multiple ML algorithms implemented
- ✅ High accuracy (up to 99.3%)
- ✅ Easy-to-use recommendation function

## 📊 Dataset

### Source
[Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset)

### Dataset Statistics
- **Total Samples:** 2,200
- **Features:** 7 numerical features
- **Target Classes:** 22 crops
- **Train-Test Split:** 80-20 (1,760 train, 440 test)

### Features Description

| Feature | Description | Range |
|---------|-------------|-------|
| N | Nitrogen level in soil | 0 - 140 |
| P | Phosphorus level in soil | 0 - 145 |
| K | Potassium level in soil | 0 - 205 |
| temperature | Temperature in Celsius | 8.83°C - 43.68°C |
| humidity | Relative humidity | 14.26% - 99.98% |
| ph | Soil pH value | 3.50 - 9.94 |
| rainfall | Rainfall in mm | 20.21mm - 298.56mm |


## 🤖 Algorithms Implemented

| Algorithm | Description | Accuracy | Scaling Required |
|-----------|-------------|----------|------------------|
| **Random Forest** | Ensemble of decision trees | 99.3% | ❌ No |
| **Decision Tree** | Tree-based classifier | 98.9% | ❌ No |
| **SVM (RBF)** | Support Vector Machine | 98.6% | ✅ Yes |
| **KNN** | K-Nearest Neighbors | 97.7% | ✅ Yes |

### Why These Algorithms?

| Algorithm | Why Suitable |
|-----------|--------------|
| **Random Forest** | Handles non-linear relationships, robust to outliers, provides feature importance |
| **Decision Tree** | Highly interpretable, can extract IF-THEN rules for farmers |
| **SVM** | Effective in high dimensions, kernel trick handles non-linear crop boundaries |
| **KNN** | Intuitive for agriculture (similar soil → similar crops) |

## 📈 Performance Metrics

### Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **Random Forest** | 99.3% | 0.993 | 0.993 | 0.993 |
| **Decision Tree** | 98.9% | 0.989 | 0.989 | 0.989 |
| **SVM** | 98.6% | 0.986 | 0.986 | 0.986 |
| **KNN** | 97.7% | 0.977 | 0.977 | 0.977 |



