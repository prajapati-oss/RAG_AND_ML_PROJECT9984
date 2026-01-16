from datasets import load_dataset
import re 
df=load_dataset("Abirate/english_quotes")
df=df['train'].to_pandas()

from nltk.tokenize import word_tokenize,sent_tokenize
def Preprocess(text):
    text=str(re.sub(r'[",.!;]',"",text))
    text=text.lower()
    return text
                            
df['quote']=df['quote'].apply(Preprocess)
df['tags']=df['tags'].apply(lambda x:" ".join(x))

df.to_csv("MycleanedDataset.csv",index=False)
print(df.head())

