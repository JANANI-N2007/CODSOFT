# Movie Genre Classification

This is a Machine Learning internship project that predicts movie genres based on their plot descriptions. The project demonstrates the end-to-end process of loading data, preprocessing text, feature engineering, model training, and evaluation.

## Project Overview

The objective is to build a classification model capable of automatically categorizing a movie into its corresponding genre based purely on its textual description. We employ Natural Language Processing (NLP) techniques, specifically TF-IDF vectorization, and compare several machine learning algorithms to find the best performing model.

## Features

- **Text Preprocessing**: Includes lowercase conversion, punctuation removal, stopword removal, and tokenization.
- **Feature Engineering**: Uses TF-IDF (Term Frequency-Inverse Document Frequency) Vectorization.
- **Model Training**: Compares Logistic Regression, Naive Bayes, and Support Vector Machine (SVM) algorithms.
- **Model Evaluation**: Generates accuracy scores, classification reports, and confusion matrices.
- **Visualizations**: Includes genre distribution charts, confusion matrix heatmaps, and a model comparison chart.
- **Custom Prediction System**: Allows users to input a custom movie plot to get a predicted genre.

## Technologies Used

- **Python**
- **Pandas** (Data manipulation)
- **NumPy** (Numerical operations)
- **Scikit-learn** (Machine learning algorithms and evaluation metrics)
- **Matplotlib & Seaborn** (Data visualization)
- **NLTK** (Natural Language Toolkit for text preprocessing)
- **Jupyter Notebook** (Interactive development environment)

## Installation Steps

1. Clone the repository:
   ```bash
   git clone https://github.com/JANANI-N2007/CODSOFT.git
   cd CODSOFT/movie-genre-classification
   ```

2. Create a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Download NLTK data (this is also handled in the notebook):
   ```python
   import nltk
   nltk.download('stopwords')
   nltk.download('punkt')
   ```

## Dataset

This project uses the [Genre Classification Dataset IMDb](https://www.kaggle.com/datasets/hijest/genre-classification-dataset-imdb) from Kaggle. 

**Instructions to setup the dataset:**
1. Download the dataset from the Kaggle link above.
2. Extract the downloaded archive.
3. Place `train_data.txt` and `test_data.txt` inside the `dataset/` directory of this project.

## How to Run the Project

### Option 1: Jupyter Notebook (For Training and Evaluation)

1. Ensure you have completed the installation steps and placed the dataset in the `dataset/` folder.
2. Start Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
3. Open `movie_genre_classification.ipynb`.
4. Run the cells sequentially from start to finish.

### Option 2: Web Application (For Genre Prediction)

**For Users:** If you just want to predict movie genres without training the model:

1. Ensure you have completed the installation steps.
2. The trained model files (`model.pkl` and `vectorizer.pkl`) should already exist in the project directory.
3. Run the web application:
   ```bash
   python app.py
   ```
4. Open your browser and go to: `http://localhost:5000`
5. Enter a movie plot description and click "Predict Genre" to get the prediction.

**For Developers:** If you need to retrain the model:

1. Ensure the dataset is in the `dataset/` folder.
2. Run the model training script:
   ```bash
   python save_model.py
   ```
3. This will create `model.pkl` and `vectorizer.pkl` files.
4. Then run the web application as shown above.

## Output

All generated plots and visual outputs (such as the genre distribution chart, model comparison, and confusion matrix heatmaps) will be displayed inline within the Jupyter Notebook and saved in the `outputs/` folder.
