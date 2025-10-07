import streamlit as st
from recommend import load_data, build_recommender, recommend_from

st.set_page_config(page_title="Music Recommendation System", layout="wide")
st.title("Music Recommendation System 🎵")

# Controls
with st.sidebar:
    st.header("Settings")
    fast = st.toggle("Fast start (recommended)", value=True,
                     help="Limits rows & features so it loads quickly.")
    use_lyrics = st.toggle("Use lyrics for similarity", value=False,
                           help="More accurate but slower.")
    max_rows = st.number_input("Max rows to load", min_value=1000, step=1000,
                               value=20000 if fast else 50000)

@st.cache_resource(show_spinner=False)
def _load_and_build(fast, max_rows, use_lyrics):
    df = load_data()
    df, cos = build_recommender(df, fast=fast, max_rows=int(max_rows) if max_rows else None,
                                use_lyrics=use_lyrics)
    return df, cos

with st.status("Loading data & building recommender…", expanded=True) as s:
    df, cosine_sim = _load_and_build(fast, max_rows, use_lyrics)
    st.write(f"✅ Loaded **{len(df):,}** rows")
    st.write("Columns:", list(df.columns))
    s.update(label="Ready!", state="complete")

songs = sorted(df["song"].dropna().unique().tolist())
if not songs:
    st.error("No song titles found. Check your CSV.")
else:
    selected_song = st.selectbox("Select a song you like:", songs)
    if st.button("Recommend"):
        result = recommend_from(selected_song, df, cosine_sim)
        if isinstance(result, str):
            st.warning(result)
        else:
            st.subheader("Recommended Songs:")
            for _, row in result.iterrows():
                st.write(f"**{row['song']}** by *{row['artist']}*")
