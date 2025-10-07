# recommend.py
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

CSV_PATH = Path(__file__).with_name("spotify_millsongdata.csv")

def load_data():
    if not CSV_PATH.exists():
        raise FileNotFoundError("spotify_millsongdata.csv not found next to recommend.py")
    df = pd.read_csv(CSV_PATH)
    # normalize column names
    rename_map = {'name':'song','track_name':'song','title':'song',
                  'artist_name':'artist','artists':'artist','lyrics':'text'}
    for k,v in rename_map.items():
        if k in df.columns and v not in df.columns:
            df.rename(columns={k:v}, inplace=True)
    if 'song' not in df.columns or 'artist' not in df.columns:
        raise KeyError(f"Need 'song' and 'artist'. Have: {list(df.columns)}")
    if 'text' not in df.columns:
        df['text'] = ''
    for c in ['song','artist','text']:
        df[c] = df[c].astype(str).fillna('')
    df.drop_duplicates(subset=['song','artist','text'], inplace=True, ignore_index=True)
    return df

def build_recommender(df, fast=True, max_rows=20000, use_lyrics=False):
    """
    fast=True   -> limits rows & features so the app starts quickly.
    max_rows    -> sample the first N rows (set None to use all).
    use_lyrics  -> include 'text' column; slower but better quality.
    """
    if max_rows:
        df = df.iloc[:max_rows].copy()

    # Build document text
    if use_lyrics:
        doc = (df['song'] + ' ' + df['artist'] + ' ' + df['text']).str.lower()
    else:
        doc = (df['song'] + ' ' + df['artist']).str.lower()

    # Vectorizer settings
    if fast:
        vectorizer = TfidfVectorizer(stop_words='english',
                                     min_df=3, max_df=0.95,
                                     max_features=50000)  # cap features so it's quick
    else:
        vectorizer = TfidfVectorizer(stop_words='english', min_df=2, max_df=0.9)

    X = vectorizer.fit_transform(doc)
    cosine_sim = linear_kernel(X, X)
    return df, cosine_sim

def recommend_from(song_name, df, cosine_sim, top_n=5):
    if not isinstance(song_name, str) or not song_name.strip():
        return "Please provide a valid song name."
    q = song_name.strip().lower()
    idxs = df.index[df['song'].str.lower() == q]
    if len(idxs) == 0:
        sub = df.index[df['song'].str.lower().str.contains(q, na=False)]
        if len(sub) == 0:
            return f"Song '{song_name}' not found in the dataset."
        base_idx = int(sub[0])
    else:
        base_idx = int(idxs[0])

    sims = list(enumerate(cosine_sim[base_idx]))
    sims.sort(key=lambda x: x[1], reverse=True)
    rec_idxs = [i for i,_ in sims if i != base_idx][:top_n]
    return df.loc[rec_idxs, ['song','artist']].reset_index(drop=True)
