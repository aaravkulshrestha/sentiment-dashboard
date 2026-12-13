# Sentiment Dashboard

A Streamlit app that classifies text as **positive**, **negative** or **neutral** and shows a confidence score.

It uses the [`cardiffnlp/twitter-roberta-base-sentiment`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment) model through Hugging Face Transformers.

## Features

- Analyze a single piece of text
- Upload a CSV, pick the text column and analyze the whole dataset
- See the sentiment breakdown in interactive charts
- Keep a history of results in a local SQLite database, and filter it by sentiment
- Download results and history as CSV

## Run it locally

```bash
git clone https://github.com/aaravkulshrestha/sentiment-dashboard.git
cd sentiment-dashboard
pip install -r requirements.txt
streamlit run app.py
```

The model is downloaded the first time you run an analysis, so that first run takes longer.

## Built with

Python · Streamlit · Transformers · PyTorch · pandas · Plotly
