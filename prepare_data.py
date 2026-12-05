import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

#80% training and 20% validation data

#english 
data_eng = pd.read_csv("StereoQueerEval_training/StereoQueerEval_EN_training.tsv", sep="\t")
#italian 
data_it = pd.read_csv("StereoQueerEval_training/StereoQueerEval_IT_training.tsv", sep="\t")
#dutch 
data_nl = pd.read_csv("StereoQueerEval_training/StereoQueerEval_NL_training.tsv", sep="\t")


#group them based on belong to which videos, so we can test it on unseen vids 
groups_eng = data_eng.groupby(["yt_title", "yt_description"]).ngroup()
groups_it = data_it.groupby(["yt_title", "yt_description"]).ngroup()
groups_nl = data_nl.groupby(["yt_title", "yt_description"]).ngroup()

splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

train_eng_idx, val_eng_idx = next(splitter.split(data_eng, groups=groups_eng))
train_it_idx, val_it_idx = next(splitter.split(data_it, groups= groups_it))
train_nl_idx, val_nl_idx = next(splitter.split(data_nl, groups =groups_nl))

#training and validation data
train_eng = data_eng.iloc[train_eng_idx]
val_eng = data_eng.iloc[val_eng_idx]

train_it = data_it.iloc[train_it_idx]
val_it = data_it.iloc[val_it_idx]

train_nl = data_nl.iloc[train_nl_idx]
val_nl = data_nl.iloc[val_nl_idx]


#split the remaining 20% into 10% validation and 10% test
groups_val_eng = val_eng.groupby(["yt_title", "yt_description"]).ngroup()
groups_val_it = val_it.groupby(["yt_title", "yt_description"]).ngroup()
groups_val_nl = val_nl.groupby(["yt_title", "yt_description"]).ngroup()

splitter = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)

new_val_eng_idx, test_eng_idx = next(splitter.split(val_eng, groups=groups_val_eng))
new_val_it_idx, test_it_idx = next(splitter.split(val_it, groups=groups_val_it))
new_val_nl_idx, test_nl_idx = next(splitter.split(val_nl, groups=groups_val_nl))

#test data
test_eng = val_eng.iloc[test_eng_idx]
test_it = val_it.iloc[test_it_idx]
test_nl = val_nl.iloc[test_nl_idx]

#new validation data
val_eng = val_eng.iloc[new_val_eng_idx]
val_it = val_it.iloc[new_val_it_idx]
val_nl = val_nl.iloc[new_val_nl_idx]


print("EN training:", len(train_eng))
print("EN validation:", len(val_eng))
print("EN test:", len(test_eng))

print("IT training:", len(train_it))
print("IT validation:", len(val_it))
print("IT test:", len(test_it))

print("NL training:", len(train_nl))
print("NL validation:", len(val_nl))
print("NL test:", len(test_nl))