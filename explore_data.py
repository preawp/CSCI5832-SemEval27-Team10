
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

analyzer = SentimentIntensityAnalyzer()

languages = ["EN", "IT", "NL"]

for lang in languages:
    path = f"StereoQueerEval_training/StereoQueerEval_{lang}_training.tsv"
    df = pd.read_csv(path, sep="\t")

    print(f"\n===== {lang} =====")
    print(f"Total samples: {len(df)}")

    print("\nStereotype distribution:")
    print(df["stereotype"].value_counts())

    print("\nClass percentages:")
    print(df["stereotype"].value_counts(normalize=True) * 100)

    print("\nMissing values:")
    print(df.isnull().sum())

    # text features
    df["char_count"] = df["yt_comment"].str.len()
    df["word_count"] = df["yt_comment"].str.split().str.len()
    df["exclamation_count"] = df["yt_comment"].str.count("!")
    df["question_count"] = df["yt_comment"].str.count(r"\?")
    df["uppercase_count"] = df["yt_comment"].str.count(r"[A-Z]")

    # sentiment for EN only
    if lang == "EN":
        sentiment = df["yt_comment"].apply(analyzer.polarity_scores)

        df["positive"] = sentiment.apply(lambda x: x["pos"])
        df["negative"] = sentiment.apply(lambda x: x["neg"])
        df["neutral"] = sentiment.apply(lambda x: x["neu"])
        df["compound"] = sentiment.apply(lambda x: x["compound"])

        print("\nAverage sentiment scores:")
        print(df.groupby("stereotype")[
            ["positive", "negative", "neutral", "compound"]
        ].mean().round(3).to_string())

    print("\nAverage text features:")
    print(df.groupby("stereotype")[
        ["char_count", "word_count", "exclamation_count",
         "question_count", "uppercase_count"]
    ].mean().round(3).to_string())


# Results:
# EN: 2989 samples (55.6% no, 44.4% yes)
# IT: 2400 samples(73% no, 27% yes)
# NL: 2238 samples (61.2% no, 38.8% yes)
# More no than yes in all languages, especially IT
# No missing values

# Text feature results:
# Stereotype comments tend to be longer in all 3 languages
# More question marks and uppercase letters on average.
# Not much difference in exclamation marks
