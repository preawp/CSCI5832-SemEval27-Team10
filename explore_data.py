
# Columns we have:
# StereoQueerEval_id
# yt_title
# yt_description
# yt_comment
# stereotype
# hate_speech
# target

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

analyzer = SentimentIntensityAnalyzer()
# Explore training data, label distribution, missing values
# and basic text features for each language.

languages = ["EN", "IT", "NL"]

for lang in languages:
    path = (
        f"StereoQueerEval_training/"
        f"StereoQueerEval_{lang}_training.tsv"
    )

    df = pd.read_csv(path, sep="\t")

    print(f"\n===== {lang} =====")
    print(f"Total samples: {len(df)}")

    print("\nStereotype distribution:")
    print(df["stereotype"].value_counts())

    print("\nClass percentages:")
    print(df["stereotype"].value_counts(normalize=True) * 100)

    print("\nMissing values:")
    print(df.isnull().sum())

    # Extract basic text features
    df["char_count"] = df["yt_comment"].str.len()
    df["word_count"] = df["yt_comment"].str.split().str.len()
    df["exclamation_count"] = df["yt_comment"].str.count("!")
    df["question_count"] = df["yt_comment"].str.count(r"\?")
    df["uppercase_count"] = df["yt_comment"].str.count(r"[A-Z]")

        # Sentiment analysis for English comments
    if lang == "EN":
        df["positive"] = df["yt_comment"].apply(
            lambda x: analyzer.polarity_scores(x)["pos"]
        )

        df["negative"] = df["yt_comment"].apply(
            lambda x: analyzer.polarity_scores(x)["neg"]
        )

        df["neutral"] = df["yt_comment"].apply(
            lambda x: analyzer.polarity_scores(x)["neu"]
        )

        df["compound"] = df["yt_comment"].apply(
            lambda x: analyzer.polarity_scores(x)["compound"]
        )

        print("\nAverage sentiment scores:")
        print(df.groupby("stereotype")[
            ["positive", "negative", "neutral", "compound"]
        ].mean().round(3))
        
        
        
    # Compare features between yes and no labels
    print("\nAverage text features:")
    print(df.groupby("stereotype")[
        ["char_count", "word_count", "exclamation_count",
         "question_count", "uppercase_count"]
    ].mean().round(3).to_string())


# Results:
# yes = contains stereotype
# no = does not contain stereotype
# EN: 2989 samples (55.6% no, 44.4% yes)
# IT: 2400 samples (73% no, 27% yes)
# NL: 2238 samples (61.2% no, 38.8% yes)
#
# All three languages have more no > yes labels,
# especially Italian. No missing values found.


# Text feature results:
# Stereotype comments tend to be longer in all languages.
# + have more question marks and uppercase letters. Not much difference in exclamation marks.