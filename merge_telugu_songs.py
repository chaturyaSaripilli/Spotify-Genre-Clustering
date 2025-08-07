import pandas as pd

# Step 1: Load your original dataset
original_df = pd.read_csv("spotify dataset.csv")
print("✅ Loaded original dataset:", original_df.shape)

# Step 2: Load the new multilingual dataset
new_df = pd.read_csv("spotify_tracks.csv")
print("✅ Loaded new dataset:", new_df.shape)

# Step 3: Filter Telugu songs
if 'language' in new_df.columns:
    telugu_df = new_df[new_df['language'].str.lower() == 'telugu']
else:
    raise ValueError("❌ 'language' column not found in spotify_tracks.csv")

print("✅ Telugu songs found:", telugu_df.shape)

# Step 4: Rename columns to match original format (adjust these as needed)
rename_dict = {
    'name': 'track_name',
    'artist': 'track_artist',  # if 'artist' column doesn't exist, replace it with the correct one like 'artists'
    'genre': 'playlist_genre'
}
telugu_df = telugu_df.rename(columns=rename_dict)

# Step 5: Add missing columns if necessary
if 'playlist_genre' not in telugu_df.columns:
    telugu_df['playlist_genre'] = 'telugu'

# Step 6: Define the required column list
needed_cols = ['track_name', 'track_artist', 'playlist_genre', 'danceability', 'energy', 'loudness', 'tempo', 'valence']

# Step 7: Only keep columns that exist (prevents crash)
existing_cols = [col for col in needed_cols if col in telugu_df.columns]
telugu_df = telugu_df[existing_cols]

# Step 8: Ensure original_df has same structure (even if some cols are missing)
for col in existing_cols:
    if col not in original_df.columns:
        original_df[col] = None

original_df = original_df[existing_cols]

# Step 9: Combine both datasets
combined_df = pd.concat([original_df, telugu_df], ignore_index=True)
print("✅ Combined dataset shape:", combined_df.shape)

# Step 10: Save to new file
combined_df.to_csv("combined_spotify_data.csv", index=False)
print("✅ Saved as 'combined_spotify_data.csv'")
