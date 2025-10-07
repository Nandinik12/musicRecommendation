import pandas as pd
from pathlib import Path

SRC = Path("spotify_millsongdata.csv")
DST = Path("spotify_millsongdata.csv")   # overwrite in place

df = pd.read_csv(SRC)

rename_map = {
    'name': 'song',
    'track_name': 'song',
    'title': 'song',
    'artist_name': 'artist',
    'artists': 'artist',
    'lyrics': 'text',
}
for k, v in rename_map.items():
    if k in df.columns and v not in df.columns:
        df.rename(columns={k: v}, inplace=True)

if 'song' not in df.columns or 'artist' not in df.columns:
    raise KeyError(f"Need 'song' and 'artist'. Have: {list(df.columns)}")

if 'text' not in df.columns:
    df['text'] = ''

for c in ['song', 'artist', 'text']:
    df[c] = df[c].astype(str).fillna('')

df.drop_duplicates(subset=['song', 'artist', 'text'], inplace=True, ignore_index=True)
df.to_csv(DST, index=False)
print("Cleaned & saved:", DST)
