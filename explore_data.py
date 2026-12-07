
#StereoQueerEval_id, yt_title, yt_description, yt_comment, stereotype(yes, no), hate_speech(no, yes_implicit, yes_explicit), target

import pandas as pd
pd.set_option("display.max_columns", None)

#english 
data_eng = pd.read_csv("StereoQueerEval_training/StereoQueerEval_EN_training.tsv", sep="\t")

#italian 
data_it = pd.read_csv("StereoQueerEval_training/StereoQueerEval_IT_training.tsv", sep="\t")

#dutch 
data_nl = pd.read_csv("StereoQueerEval_training/StereoQueerEval_NL_training.tsv", sep="\t")


#count number of row
print("EN:", len(data_eng))
print("IT:", len(data_it))
print("NL:", len(data_nl))

#stereotype distribution
print("EN:" , data_eng["stereotype"].value_counts())
print("IT:",data_it["stereotype"].value_counts())
print("NL:",data_nl["stereotype"].value_counts())

#checking missing values, no missing values
print(data_eng.isnull().sum())
print(data_it.isnull().sum())
print(data_nl.isnull().sum())

#text features 
#does comments with steoreotypes tend to be longer than the one that aren't?

#count characters in each comment
data_eng["char_count"] = data_eng["yt_comment"].str.len()
data_it["char_count"] = data_it["yt_comment"].str.len()
data_nl["char_count"] = data_nl["yt_comment"].str.len()

#count words
data_eng["word_count"] = data_eng["yt_comment"].str.split().str.len()
data_it["word_count"] = data_it["yt_comment"].str.split().str.len()
data_nl["word_count"] = data_nl["yt_comment"].str.split().str.len()

#count uppercase letters
data_eng["uppercase_count"] = data_eng["yt_comment"].str.count("[A-Z]")
data_it["uppercase_count"] = data_it["yt_comment"].str.count("[A-Z]")
data_nl["uppercase_count"] = data_nl["yt_comment"].str.count("[A-Z]")

#count lowercase letters
data_eng["lowercase_count"] = data_eng["yt_comment"].str.count("[a-z]")
data_it["lowercase_count"] = data_it["yt_comment"].str.count("[a-z]")
data_nl["lowercase_count"] = data_nl["yt_comment"].str.count("[a-z]")

#count exclamation marks
data_eng["exclamation_count"] = data_eng["yt_comment"].str.count("!")
data_it["exclamation_count"] = data_it["yt_comment"].str.count("!")
data_nl["exclamation_count"] = data_nl["yt_comment"].str.count("!")

#count question marks
data_eng["question_count"] = data_eng["yt_comment"].str.count(r"\?")
data_it["question_count"] = data_it["yt_comment"].str.count(r"\?")
data_nl["question_count"] = data_nl["yt_comment"].str.count(r"\?")


print(data_eng[["char_count", "word_count", "uppercase_count", "lowercase_count", "exclamation_count", "question_count"]].head())
print(data_it[["char_count", "word_count", "uppercase_count", "lowercase_count", "exclamation_count", "question_count"]].head())
print(data_nl[["char_count", "word_count", "uppercase_count", "lowercase_count", "exclamation_count", "question_count"]].head())

#sensimental score, removed bc doesn't work well for italian and dutch

#compare features for yes and no
print("EN:", data_eng.groupby("stereotype").mean(numeric_only=True))
print("IT:", data_it.groupby("stereotype").mean(numeric_only=True))
print("NL:", data_nl.groupby("stereotype").mean(numeric_only=True))

#notes
#stereotype comments tend to be longer in every language 
#exclaimation marks not really matter so might excluded that  

#Persian 
data_fa = pd.read_csv("StereoQueerEval_FA_development.tsv", sep="\t")

print("FA:", len(data_fa))
print("FA:", data_fa["stereotype"].value_counts())
print(data_fa.isnull().sum())