from pathlib import Path

import pandas as pd
import streamlit as st

from src.recommender import SVDModel, recommend, temporal_split

ROOT = Path(__file__).resolve().parents[1]
ratings = pd.read_csv(ROOT / "artifacts" / "ratings_demo.csv")
movies = pd.read_csv(ROOT / "artifacts" / "movies_demo.csv")
train, _ = temporal_split(ratings)
model = SVDModel().fit(train)

st.set_page_config(page_title="Personalized Content Discovery", layout="wide")
st.title("Personalized Content Discovery")
st.caption("Demo recommender using temporal validation and truncated SVD")
user = st.selectbox("Select a user", sorted(ratings.user_id.unique()))
items = recommend(model, train, int(user), movies.movie_id.to_numpy(), k=10)
frame = pd.DataFrame(items, columns=["movie_id", "predicted_rating"]).merge(movies, on="movie_id")
st.dataframe(frame[["title", "year", "genre", "predicted_rating"]], use_container_width=True)
st.info("Cold-start strategy: popular, high-rated titles until sufficient interaction history exists.")
