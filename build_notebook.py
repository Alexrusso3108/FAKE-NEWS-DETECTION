import json

notebook = {
    "cells": [],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.8"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

def add_markdown(text):
    lines = text.strip().split("\n")
    source = [line + "\n" for line in lines[:-1]] + [lines[-1]] if lines else []
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": source
    })

def add_code(text):
    lines = text.strip().split("\n")
    source = [line + "\n" for line in lines[:-1]] + [lines[-1]] if lines else []
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source
    })

# 1. Introduction
add_markdown("""# Fake News Detection System using Machine Learning & NLP

## 1. Title of the Project
Fake News Detection System using Machine Learning & NLP

## 2. Objective
The main objectives of this project are:
- Detect whether a news article is Fake or Real
- Prevent the spread of misinformation
- Provide a reliable automated verification system
- Use Natural Language Processing (NLP) for text analysis

## 3. Problem Statement
With the rapid growth of social media, fake news spreads faster than real news. Manual verification is time-consuming, and people often cannot distinguish between real and fake information. This project aims to automatically classify news articles using machine learning.

## 4. Proposed Solution
Develop a system that takes news text as input, processes and analyzes the content, and uses ML/NLP models to classify it as Fake News (0) or Real News (1).

## 5. Technologies Used
- **Programming Language:** Python
- **Libraries:** Pandas, NumPy, Scikit-learn, NLTK/SpaCy, Matplotlib, Seaborn
- **Tools:** Jupyter Notebook""")

# Setup Code
add_code("""# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

# Download necessary NLTK data
nltk.download('stopwords')""")

# 2. Dataset Description & Loading
add_markdown("""## 6. Dataset Description & Step 1: Data Collection
The dataset contains news articles with features like `id`, `title`, `text`, `author`, and `label` (Fake = 0, Real = 1).""")

add_code("""# Load the datasets
# Make sure True.csv and Fake.csv are in the same folder as this notebook
true_df = pd.read_csv('True.csv')
fake_df = pd.read_csv('Fake.csv')

# Add labels (1 for Real, 0 for Fake)
true_df['label'] = 1
fake_df['label'] = 0

# Combine datasets
df = pd.concat([true_df, fake_df], axis=0)

# Shuffle the data so true and fake are mixed
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# The dataset is quite large (~40k rows), so let's use a sample of 10,000 to speed up training
df = df.head(10000)

# Display the first few rows
display(df.head())""")

# 3. Data Preprocessing & Text Cleaning
add_markdown("""## Step 2 & 3: Data Preprocessing and Text Cleaning
- Handle missing values
- Remove duplicates
- NLP text cleaning: lowercase, remove punctuation, remove stopwords, stemming.""")

add_code("""# Step 2: Preprocessing
# Fill missing values with empty strings
df = df.fillna('')

# Combine title and text into a single feature for better context
# (This ISOT dataset doesn't have an 'author' column)
df['content'] = df['title'] + ' ' + df['text']

# Step 3: Text Cleaning (NLP)
port_stem = PorterStemmer()
# Convert stopwords to a set for O(1) much faster lookup (this speeds up processing by >10x)
stop_words = set(stopwords.words('english'))

def stemming(content):
    # Remove non-alphabet characters
    stemmed_content = re.sub('[^a-zA-Z]', ' ', content)
    # Convert to lowercase
    stemmed_content = stemmed_content.lower()
    # Split into words
    stemmed_content = stemmed_content.split()
    # Apply stemming and remove stopwords
    stemmed_content = [port_stem.stem(word) for word in stemmed_content if not word in stop_words]
    # Join back into a string
    stemmed_content = ' '.join(stemmed_content)
    return stemmed_content

print("Cleaning text data...")
df['content'] = df['content'].apply(stemming)
print("Text cleaning complete.")
display(df[['content', 'label']].head())""")

# 4. Feature Extraction
add_markdown("""## Step 4: Feature Extraction
Convert text into numerical form using TF-IDF (Term Frequency–Inverse Document Frequency).""")

add_code("""# Separate data and labels
X = df['content'].values
Y = df['label'].values

# Convert textual data to numerical data using TF-IDF Vectorizer
vectorizer = TfidfVectorizer()
vectorizer.fit(X)

X = vectorizer.transform(X)

print(f"Shape of X after TF-IDF vectorization: {X.shape}")""")

# 5. Model Training
add_markdown("""## Step 5 & 6: Model Selection and Training
Apply multiple ML algorithms:
- Logistic Regression
- Naive Bayes
- Support Vector Machine (SVM)
- Random Forest""")

add_code("""# Split the dataset into training and testing sets (80% train, 20% test)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, stratify=Y, random_state=2)

# Initialize models
models = {
    "Logistic Regression": LogisticRegression(),
    "Naive Bayes": MultinomialNB(),
    "Support Vector Machine": SVC(kernel='linear'),
    "Random Forest": RandomForestClassifier(random_state=42)
}

# Dictionary to store trained models
trained_models = {}

print("Training models...")
for name, model in models.items():
    model.fit(X_train, Y_train)
    trained_models[name] = model
    print(f"{name} trained successfully.")""")

# 6. Model Evaluation
add_markdown("""## Step 8: Model Evaluation
Evaluate models using Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.""")

add_code("""# Evaluate models
results = []

for name, model in trained_models.items():
    # Predictions on test data
    Y_pred = model.predict(X_test)
    
    # Calculate metrics
    acc = accuracy_score(Y_test, Y_pred)
    prec = precision_score(Y_test, Y_pred, zero_division=0)
    rec = recall_score(Y_test, Y_pred, zero_division=0)
    f1 = f1_score(Y_test, Y_pred, zero_division=0)
    
    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1
    })
    
    # Plot Confusion Matrix
    cm = confusion_matrix(Y_test, Y_pred)
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Fake', 'Real'], yticklabels=['Fake', 'Real'])
    plt.title(f'Confusion Matrix - {name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.show()

# Display comparison metrics
results_df = pd.DataFrame(results)
display(results_df)

# Visualize model comparison
plt.figure(figsize=(10, 5))
sns.barplot(x='Model', y='Accuracy', data=results_df, palette='viridis')
plt.title('Model Accuracy Comparison')
plt.ylim(0, 1.1)
plt.show()""")

# 7. Prediction
add_markdown("""## Step 7: Prediction
Testing the best model with new input text.""")

add_code("""# Assuming Logistic Regression is our selected model
best_model = trained_models["Logistic Regression"]

def predict_news(news_text):
    # Clean the input text
    cleaned_text = stemming(news_text)
    # Vectorize the text
    vectorized_text = vectorizer.transform([cleaned_text])
    # Predict
    prediction = best_model.predict(vectorized_text)
    
    if prediction[0] == 0:
        return "Fake News"
    else:
        return "Real News"

# Test the prediction function
sample_news_1 = "Scientists have discovered a new planet that supports life."
sample_news_2 = "Breaking: Drinking bleach cures all diseases!"

print(f"Sample 1 Prediction: {predict_news(sample_news_1)}")
print(f"Sample 2 Prediction: {predict_news(sample_news_2)}")""")

# 8. Conclusion
add_markdown("""## Conclusion, Advantages & Limitations

**Advantages:**
- Fast and automated detection
- Reduces misinformation spread
- Scalable system

**Limitations:**
- Depends on dataset quality
- Cannot detect satire easily
- May struggle with new types of fake news

**Future Enhancements:**
- Deep Learning models (LSTM, BERT)
- Real-time browser extension
- Multilingual fake news detection""")

with open('Fake_News_Detection.ipynb', 'w') as f:
    json.dump(notebook, f, indent=1)

print("Notebook generated successfully!")
