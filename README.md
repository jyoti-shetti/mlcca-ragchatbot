# ISRO Recruitment AI Assistant

A Retrieval-Augmented Generation chatbot
that answers questions from ISRO recruitment
notification documents.

## Technologies

- Python
- Streamlit
- Google Gemini
- Gemini Embeddings
- PyMuPDF
- NumPy

## Features

- Upload recruitment notification PDFs
- Extract and process document text
- Generate embeddings
- Perform semantic similarity search
- Generate answers using Gemini
- Provide source page references

## Installation

Install dependencies:

pip install -r requirements.txt

Configure your Gemini API key in .env.

## Run

streamlit run app.py