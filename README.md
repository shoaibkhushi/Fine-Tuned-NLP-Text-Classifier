<<<<<<< HEAD
# Fine-Tuned NLP Text Classifier — Sentiment Analysis

A beginner-friendly IEEE LGU AI/ML capstone starter project. It fine-tunes a pretrained
DistilBERT model on the public Rotten Tomatoes dataset and provides a Streamlit interface.

## Project choice
**Task:** Binary sentiment analysis  
**Classes:** 0 = Negative, 1 = Positive  
**Dataset:** `rotten_tomatoes` from Hugging Face Datasets  
**Model:** `distilbert-base-uncased` (pretrained DistilBERT)

## Important
The project instructions specify Google Colab as the required development environment.
Use a Colab GPU runtime when available. This repository contains code and instructions,
not pretrained model weights or completed evaluation results. You must run training
yourself and report your actual metrics.

## Files
- `notebooks/Capstone_DistilBERT_Sentiment.ipynb` — step-by-step Colab notebook
- `src/train.py` — training and evaluation script
- `src/app.py` — Streamlit user interface
- `requirements.txt` — Python dependencies
- `STUDY_GUIDE.pdf` — basic-to-advanced explanation and viva preparation

## Run in Google Colab
1. Upload/open the notebook in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** if available.
3. Run the cells from top to bottom.
4. Training downloads the dataset and pretrained model automatically.
5. The fine-tuned model is saved in `sentiment_model/`.
6. Download the entire `sentiment_model` folder from Colab and put it beside `app.py`
   in your local project folder.

## Run the Streamlit app locally
Use Python 3.10–3.12 recommended for broad package compatibility.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run src/app.py
```

Place `sentiment_model/` in the project root before launching the app. If you keep
`app.py` in `src/`, the model folder is still expected in the current working directory
(the project root when you run the command above).

## Training locally (optional)
The official capstone environment is Colab. If you want to experiment locally:

```bash
pip install -r requirements.txt
python src/train.py
```

## Evaluation
The notebook/script reports accuracy, precision, recall and F1-score on the test split.
Do not invent or copy metrics. Record the values produced by your own run in your report.

## Dataset and acknowledgement
Dataset: Hugging Face `rotten_tomatoes` dataset.
Model: Hugging Face `distilbert-base-uncased`.
Acknowledge the dataset and model in your final report and GitHub README. Check their
dataset/model cards for licensing and citation requirements before public redistribution.

## Suggested GitHub structure after training
```text
project/
├── notebooks/
├── src/
├── sentiment_model/       # optional; large files, use Git LFS or model hosting
├── screenshots/
├── README.md
├── requirements.txt
└── STUDY_GUIDE.pdf
```

## Viva reminder
You should be able to explain why you selected the dataset, what tokenization does,
what fine-tuning changes, why you use a separate test set, and what each evaluation metric
means. See `STUDY_GUIDE.pdf`.
=======
# Fine-Tuned-NLP-Text-Classifier
>>>>>>> 0f65f604ef8d70695318415ecfa4e5610b9b26c8
