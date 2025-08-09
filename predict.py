import argparse, joblib, json

parser = argparse.ArgumentParser(description='Predict fake/real for input headline(s).')
parser.add_argument('--model', default='model.joblib')
parser.add_argument('--threshold', type=float, default=0.5, help='Decision threshold on P(fake)')
parser.add_argument('headline', nargs='+', help='One or more headlines')
args = parser.parse_args()

bundle = joblib.load(args.model)
pipe = bundle['model']
probs = pipe.predict_proba(args.headline)[:,1]

for h, p in zip(args.headline, probs):
    pred = int(p >= args.threshold)
    print(json.dumps({"headline": h, "p_fake": float(p), "pred_label": pred}))
