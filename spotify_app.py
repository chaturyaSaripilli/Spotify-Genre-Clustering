# spotify_streamlit_app.py - Streamlit Web App for Spotify Genre Clustering

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

# Page config
st.set_page_config(page_title="Spotify Genre Clustering", layout="wide")
st.title("🎧 Spotify Genre Grouping & Recommendation App")

# Load combined dataset
@st.cache_data
def load_data():
    df = pd.read_csv("combined_spotify_data.csv")
    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

df = load_data()
st.success("✅ Combined Dataset Loaded Successfully!")

# Features to use
selected_features = ['danceability', 'energy', 'loudness', 'tempo', 'valence']

# Standardize and cluster
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df[selected_features])

kmeans = KMeans(n_clusters=5, random_state=42)
df['cluster'] = kmeans.fit_predict(scaled_data)

pca = PCA(n_components=2)
pca_result = pca.fit_transform(scaled_data)
df['pca1'] = pca_result[:, 0]
df['pca2'] = pca_result[:, 1]

# Tabs
viz_tab, recommend_tab = st.tabs(["📊 Visualizations", "🎵 Recommendations"])

# 📊 Visualizations
with viz_tab:
    st.subheader("Genre Distribution")
    genre_count = df['playlist_genre'].value_counts()
    st.bar_chart(genre_count)

    st.subheader("PCA Cluster Plot")
    fig, ax = plt.subplots()
    sns.scatterplot(data=df, x='pca1', y='pca2', hue='cluster', palette='tab10', ax=ax)
    st.pyplot(fig)

    st.subheader("Correlation Heatmap")
    fig2, ax2 = plt.subplots()
    sns.heatmap(df[selected_features].corr(), annot=True, cmap='coolwarm', ax=ax2)
    st.pyplot(fig2)

# 🎵 Recommendations
with recommend_tab:
    st.subheader("Get Song Recommendations")
    song_input = st.text_input("Enter an exact song name from the dataset:")

    def recommend_songs(song_name, top_n=5):
        matches = df[df['track_name'].str.lower() == song_name.lower()]
        if matches.empty:
            return None
        index = matches.index[0]
        similarity_matrix = cosine_similarity([scaled_data[index]], scaled_data)
        similar_indices = similarity_matrix[0].argsort()[::-1][1:top_n+1]
        return df.iloc[similar_indices][['track_name', 'track_artist', 'playlist_genre']]

    if song_input:
        recommendations = recommend_songs(song_input)
        if recommendations is not None:
            st.success("Here are songs similar in style:")
            st.dataframe(recommendations)
        else:
            st.warning("❌ Song not found. Please enter an exact name.")