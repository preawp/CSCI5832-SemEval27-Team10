""" Splitting the training data for each language since no development sets were provided."""

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

files = {
    "EN": "StereoQueerEval_training/StereoQueerEval_EN_training.tsv",
    "IT": "StereoQueerEval_training/StereoQueerEval_IT_training.tsv",
    "NL": "StereoQueerEval_training/StereoQueerEval_NL_training.tsv",
}
fa_file = "StereoQueerEval_FA_development.tsv"


def read_file(path, lang):
    df = pd.read_csv(path, sep="\t").fillna("")      
    df["lang"] = lang                                
    df["label"] = (df["stereotype"] == "yes").astype(int)
    return df

def load_splits():
    train_parts = [] 
    val_parts = []
    
    for lang, path in files.items():
        df = read_file(path, lang)
        
        #group and split by video context 
        groups_vid = df.groupby(["yt_title", "yt_description"]).ngroup()
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

        train_idx, val_idx = next(splitter.split(df, groups=groups_vid))
        train_parts.append(df.iloc[train_idx])
        val_parts.append(df.iloc[val_idx])

    train_df = pd.concat(train_parts, ignore_index=True)
    val_df = pd.concat(val_parts, ignore_index=True)
    fa_df = read_file(fa_file, "FA")

    print("train: ", len(train_df))
    print("validation: ", len(val_df))
    print("Persian: ", len(fa_df))

    return train_df, val_df, fa_df