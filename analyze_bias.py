import argparse
import pandas as pd

parser = argparse.ArgumentParser(description='Simple topic bias analysis by keyword buckets.')
parser.add_argument('--data', required=True, help='CSV with columns: headline, label (0=real,1=fake)')
args = parser.parse_args()

df = pd.read_csv(args.data)

buckets = {
    'politics': ['election','trump','biden','congress','senate','minister','policy','vote'],
    'health': ['covid','vaccine','cancer','diet','health','virus','flu','doctor'],
    'celebrity': ['celebrity','hollywood','actor','actress','singer','album','rumor'],
    'finance': ['stocks','market','bitcoin','crypto','economy','bank','inflation']
}

summary = []
for topic, keys in buckets.items():
    mask = df['headline'].str.lower().str.contains('|'.join(keys), regex=True)
    sub = df[mask]
    if len(sub)==0:
        continue
    fake_rate = sub['label'].mean()
    summary.append({'topic': topic, 'n': len(sub), 'fake_share': round(float(fake_rate),4)})

print(pd.DataFrame(summary).to_string(index=False))
