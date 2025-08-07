# genre_grouping.py - Spotify Genre Grouping and Recommendation System

# 📦 Step 1: Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

# 📥 Step 2: Load Dataset
df = pd.read_csv("spotify dataset.csv")
print("Initial Data Shape:", df.shape)
print(df.head())

# 🧹 Step 3: Data Preprocessing
df.drop_duplicates(inplace=True)
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)
print(df.info())
print(df.describe())

# 🎨 Step 4: Visualizations
plt.figure(figsize=(10, 5))
sns.countplot(data=df, x='playlist_genre', order=df['playlist_genre'].value_counts().index)
plt.title('Distribution of Playlist Genres')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("genre_distribution.png")
plt.close()

selected_features = ['danceability', 'energy', 'loudness', 'tempo', 'valence']
sns.pairplot(df[selected_features])
plt.savefig("pairplot.png")
plt.close()

# 🔍 Step 5: Correlation Matrix
plt.figure(figsize=(10, 8))
sns.heatmap(df[selected_features].corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Matrix")
plt.savefig("correlation_matrix.png")
plt.close()

# 🤖 Step 6: Clustering with KMeans
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df[selected_features])

inertia = []
k_range = range(1, 11)
for k in k_range:
    model = KMeans(n_clusters=k, random_state=42)
    model.fit(scaled_data)
    inertia.append(model.inertia_)

plt.plot(k_range, inertia, 'bo-')
plt.xlabel('Number of Clusters')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k')
plt.savefig("elbow_plot.png")
plt.close()

k = 5
kmeans = KMeans(n_clusters=k, random_state=42)
df['cluster'] = kmeans.fit_predict(scaled_data)

pca = PCA(n_components=2)
pca_result = pca.fit_transform(scaled_data)
df['pca1'] = pca_result[:, 0]
df['pca2'] = pca_result[:, 1]

plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='pca1', y='pca2', hue='cluster', palette='tab10')
plt.title("Cluster Visualization in 2D")
plt.savefig("cluster_plot.png")
plt.close()

# 🎧 Step 7: Simple Recommendation System

def recommend_songs_by_index(song_index, top_n=5):
    similarity_matrix = cosine_similarity([scaled_data[song_index]], scaled_data)
    similar_indices = similarity_matrix[0].argsort()[::-1][1:top_n+1]
    return df.iloc[similar_indices][['track_name', 'track_artist', 'playlist_genre']]

def recommend_songs_by_name(song_name, top_n=5):
    matches = df[df['track_name'].str.lower() == song_name.lower()]
    if matches.empty:
        return f"Song '{song_name}' not found. Please check spelling or try another."
    index = matches.index[0]
    return recommend_songs_by_index(index, top_n)

# Example usage
print("Recommended Songs for index 10:")
print(recommend_songs_by_index(10))

# Try recommendation by song name
song_input = input("Enter a song name to get recommendations: ")
recommendations = recommend_songs_by_name(song_input)
print("\nRecommended Songs:")
print(recommendations)
