import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

#Eng first
df = pd.read_csv(
    "StereoQueerEval_training/StereoQueerEval_EN_training.tsv",
    sep="\t"
)
# Group comments by video context
groups = df.groupby(["yt_title", "yt_description"]).ngroup()

# Split data by video context
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, val_idx = next(splitter.split(df, groups=groups))

train_df = df.iloc[train_idx]
val_df = df.iloc[val_idx]

print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))

print("\nTraining label distribution:")
print(train_df["stereotype"].value_counts())

print("\nValidation label distribution:")
print(val_df["stereotype"].value_counts())

# Results (EN):
# Training: 2391 samples
# Validation: 598 samples
# Both sets have similar label distributions.
# Check if video contexts overlap between training and validation

train_videos = set(zip(train_df["yt_title"], train_df["yt_description"]))
val_videos = set(zip(val_df["yt_title"], val_df["yt_description"]))

overlap = train_videos.intersection(val_videos)

print("\nUnique training video contexts:", len(train_videos))
print("Unique validation video contexts:", len(val_videos))
print("Overlapping video contexts:", len(overlap))