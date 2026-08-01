import streamlit as st
import pandas as pd
import numpy as np
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk

# --- Download NLTK data on the cloud (crucial) ---
@st.cache_resource
def load_nltk():
    nltk.download('stopwords')
    return stopwords.words('english')

# --- Load Data and Build Model (Runs ONLY ONCE) ---
@st.cache_resource
def load_data_and_build_model():
    # 1. Load the raw CSV
    df = pd.read_csv('udemy_courses.csv')  # Make sure this filename matches your repo
    
    # 2. Clean the data (copy your exact preprocessing from the notebook)
    df = df.dropna(subset=['course_title'])
    df['combined_text'] = df['course_title']
    
    stop_words = set(load_nltk())
    ps = PorterStemmer()
    
    def clean_text(text):
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        words = text.split()
        words = [ps.stem(word) for word in words if word not in stop_words]
        return ' '.join(words)
    
    df['clean_text'] = df['combined_text'].apply(clean_text)
    
    # 3. Build TF-IDF Matrix
    tfidf = TfidfVectorizer(max_features=5000)
    tfidf_matrix = tfidf.fit_transform(df['clean_text'])
    
    # 4. Compute Cosine Similarity
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    return df, cosine_sim

# --- Load everything ONCE ---
df, cosine_sim = load_data_and_build_model()

# --- Recommendation Function ---
def recommend_by_title(title, num_recommendations=5):
    indices = pd.Series(df.index, index=df['course_title']).drop_duplicates()
    if title not in indices:
        return pd.DataFrame()
    
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:num_recommendations+1]
    
    course_indices = [i[0] for i in sim_scores]
    results = df.iloc[course_indices][['course_title', 'subject']].copy()
    results['Similarity_Score'] = [round(score, 3) for _, score in sim_scores]
    return results

# --- Streamlit UI ---
st.set_page_config(page_title="Course Recommender", layout="centered")
st.title("🎓 AI Course Recommender")
st.markdown("Find your next online course based on what you already like.")

course_titles = df['course_title'].tolist()
selected_course = st.selectbox("Type or select a course you've taken:", course_titles)
num_recs = st.slider("How many recommendations?", 3, 10, 5)

if st.button("Get Recommendations"):
    with st.spinner("Finding similar courses..."):
        results = recommend_by_title(selected_course, num_recs)
    
    if results.empty:
        st.warning("No recommendations found.")
    else:
        st.success(f"Top {len(results)} recommendations:")
        for i, row in results.iterrows():
            st.markdown(f"**{row['course_title']}**  *(Subject: {row['subject']})*  — Similarity: {row['Similarity_Score']}")
            st.divider()