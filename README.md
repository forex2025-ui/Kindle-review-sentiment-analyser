# Kindle Review Sentiment Analysis

This project performs sentiment analysis on Kindle reviews using
Amazon Review datasets by Julian McAuley.

## Pipeline
- Raw JSON review data
- Text preprocessing
- TF-IDF feature extraction
- Logistic Regression classifier
- Streamlit demo app

## Dataset
Dataset is not included due to GitHub size limits.

Source:
https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023

## Run
```bash
pip install -r requirements.txt
python src/data_loader.py
python src/train_model.py
python src/evaluate.py
streamlit run app/streamlit_app.py
