import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from preprocess import preprocess_text

df = pd.read_csv('app/data/faqs.csv')

df['processed_question'] = df['question'].apply(preprocess_text)

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

question_embeddings = model.encode(df['processed_question'].tolist())

def get_best_answer(user_query):
    processed_query = preprocess_text(user_query)

    query_embedding = model.encode([processed_query])

    similarities = cosine_similarity(query_embedding, question_embeddings)

    best_match_index = similarities.argmax()

    best_score = similarities[0][best_match_index]

    if best_score < 0.4:
        return {
            "answer": "Sorry, I could not understand your question.",
            "score": float(best_score)
        }

    return {
        "answer": df.iloc[best_match_index]['answer'],
        "score": float(best_score)
    }