# Fake News Classifier (Naive Bayes on Headlines)

Train a simple but strong baseline on headline text.

## How it works
- TF-IDF vectorization with 1–2-gram features
- Multinomial Naive Bayes
- Precision–recall evaluation with Average Precision metric
- CLI for thresholded predictions
- Quick topic bias snapshot with keyword buckets

## Setup
```bash
cd fake_news_classifier_nlp
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Train
```bash
# CSV must have columns: headline,label (0=real,1=fake)
python train.py --data data/news_headlines.csv --model_out model.joblib
```

## Predict
```bash
python predict.py --model model.joblib "Breaking: Central bank signals rate hike" "You won’t believe what this actor said!"
```

## Topic Bias Snapshot
```bash
python analyze_bias.py --data data/news_headlines.csv
```

## Sample Data
A sample dataset is included in `data/news_headlines.csv` for quick testing.

## Screenshots
![Training Output](images/training_output.png)
![Prediction CLI](images/prediction_cli.png)


## Sample Dataset
A small starter CSV is included at `data/news_headlines_sample.csv` (30 rows). Use it to sanity-check training.

## Example Precision–Recall Curve
![PR Curve](assets/pr_curve_example.png)
