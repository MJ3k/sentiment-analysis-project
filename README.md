# Sentiment Analysis of Movie Reviews

## Overview
This project performs sentiment analysis on the IMDB movie review dataset. The goal is to classify reviews as positive or negative using supervised machine learning models.

We implement and compare three models:
* Naive Bayes
* Logistic Regression
* Support Vector Machines (SVM)

Experimental results show that SVM achieves the best performance among the evaluated models in this study.

## Dataset
The IMDB dataset can be downloaded from: 
https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

After downloading, place `IMDB Dataset.csv` in the project folder.

## Requirements
This project requires Python 3 and the following libraries:

* pandas
* scikit-learn
* nltk
* beautifulsoup4

You can install them manually using:

pip install pandas scikit-learn nltk beautifulsoup4

## How to Run
Run the main script:
python project.py

## Project Structure
* project.py → main script
* README.md → project description

## Notes
* The script will preprocess text, train models, and output validation and test results.
* The best model is selected based on F1-score.
