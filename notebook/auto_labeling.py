import pandas as pd
import torch
from transformers import pipeline
from tqdm import tqdm

device = 0 if torch.cuda.is_available() else -1
print(f"Menggunakan device: {'GPU' if device == 0 else 'CPU'}")

print("Memuat model IndoBERT...")
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="mdhugol/indonesia-bert-sentiment-classification",
    device=device
)

input_file = "../dataset/dataset_raw_indonesia.csv"
df = pd.read_csv(input_file)

print(f"Total data yang akan dilabeli: {len(df)} baris")

def get_sentiment(text):
    try:
        short_text = str(text)[:1500]
        result = sentiment_pipeline(short_text)
        return result[0]['label']
    except Exception:
        return "neutral"

tqdm.pandas(desc="Melabeli Komentar")
df['label'] = df['comment'].progress_apply(get_sentiment)

label_mapping = {
    'LABEL_0': 'negative',
    'LABEL_1': 'neutral',
    'LABEL_2': 'positive',
    'positive': 'positive',
    'neutral': 'neutral',
    'negative': 'negative'
}
df['label'] = df['label'].map(label_mapping).fillna(df['label'])

output_file = "../dataset/dataset_berlabel_ai_mahasiswa.csv"
df.to_csv(output_file, index=False, encoding='utf-8')

print(f"\nSelesai! Dataset berlabel telah disimpan di {output_file}")
print("Distribusi Kelas:")
print(df['label'].value_counts())