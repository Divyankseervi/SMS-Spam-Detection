# SMS Spam Detection

An NLP classification model to distinguish SMS spam messages from legitimate (ham) messages.

## Overview
Implements a full NLP text cleaning pipeline including lowercase conversion, regex URL/phone stripping, stopword removal, and Porter Stemming. Features are extracted via TF-IDF. Models:
- Multinomial Naive Bayes
- Logistic Regression
- Linear SVM
- Random Forest

## Dataset
Uses the [SMS Spam Collection Dataset (UCI)](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset).

## Run
```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
python sms_spam_detection.py
```

## Results
Outputs including Ham/Spam word clouds, coefficient analyses for spam identification, and classification reports are saved in the `outputs/` directory.
