import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, precision_recall_curve, average_precision_score
import joblib

parser = argparse.ArgumentParser(description='Train a Naive Bayes fake news classifier (headline-level).')
parser.add_argument('--data', required=True, help='CSV with columns: headline, label (0=real,1=fake)')
parser.add_argument('--model_out', default='model.joblib')
args = parser.parse_args()

df = pd.read_csv(args.data)
df = df.dropna(subset=['headline','label'])
X = df['headline'].astype(str)
y = df['label'].astype(int)

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

pipe = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1,2), min_df=2, max_df=0.9)),
    ('nb', MultinomialNB(alpha=0.5))
])

pipe.fit(Xtr, ytr)
yprob = pipe.predict_proba(Xte)[:,1]
ypred = (yprob >= 0.5).astype(int)

print(classification_report(yte, ypred, digits=4))

prec, rec, thr = precision_recall_curve(yte, yprob)
ap = average_precision_score(yte, yprob)
print(f'Average Precision (area under PR): {ap:.4f}')

joblib.dump({'model': pipe}, args.model_out)
print(f'Model saved to {args.model_out}')
