import pandas as pd
import joblib
import re  # regular expression library -> used for text cleaning (https://abc.com these type of texts)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder    # cateegorY here it is used for output
from sklearn.feature_extraction.text import TfidfVectorizer    # converts features data into btw 0 to 1 based on their importance [0.23 0.45 0.11 0.67 ....]
from sklearn.pipeline import Pipeline  
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report


# Loading Dataset

df = pd.read_csv(r"C:\Users\mdsah\OneDrive\Desktop\PYTHON BASICS\Machine Learning\projects\resume classifier\UpdatedResumeDataSet.csv")

df.columns = df.columns.str.strip()  # remove extra spaces from columns
print(df.head())
print(df.columns)

df.dropna(inplace=True)      # missing value's row delete
df.drop_duplicates(inplace=True)   # duplicate rows remove



# Rename columns (if needed)



# Remove Missing Values
df.dropna(inplace=True)


# Text Cleaning Function
# remove unneccesary words like url, numbers etc
def clean_text(text): 
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)  #URL remove
    text = re.sub(r"www\S+", "", text) #www remove
    text = re.sub(r"[^a-zA-Z ]", " ", text)   # numbers and symbol
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["Resume"] = df["Resume"].apply(clean_text)    # apply clean_text function into each email  


#label encoder 
encoder = LabelEncoder()

df["Category"] = encoder.fit_transform(df["Category"])

# ==========================
# Features and Target
# ==========================

X = df["Resume"]

y = df["Category"]

# ==========================
# Train Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================
# Pipeline
# ==========================

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", max_features=5000)),
    ("model", MultinomialNB())
])


# model Train

pipeline.fit(X_train, y_train)

# ==========================
# Prediction
# ==========================

pred = pipeline.predict(X_test)

# ==========================
# Accuracy
# ==========================

acc = accuracy_score(y_test, pred)

print("\nAccuracy :", round(acc * 100, 2), "%")

print("\nClassification Report\n")

print(classification_report(
    y_test,
    pred,
    target_names=encoder.classes_
))

# ==========================
# Save Model
# ==========================

joblib.dump(pipeline, "resume_classifier.pkl")
joblib.dump(encoder, "label_encoder.pkl")

print("\nModel Saved Successfully!")