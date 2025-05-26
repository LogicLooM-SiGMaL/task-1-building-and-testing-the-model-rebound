# Please write your code for the best performing system here ...
import pandas as pd
import re
df = pd.read_csv('TRAIN.csv')

#Removes Punctuations
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text

df["title_clean"] = df["title"].apply(clean_text)
df['text_clean'] = df["text"].apply(clean_text)

print(df.columns)
print(df["title_clean"])
