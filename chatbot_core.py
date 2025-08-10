import json
import pandas as pd
import sys
from sqlalchemy import create_engine
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import google.generativeai as genai
import os

from sentence_transformers import SentenceTransformer
from sentence_transformers.models import Transformer, Pooling


# --- Step 1: Connect to the Database ---
try:
    MYSQL_USER = 'root'
    MYSQL_PASSWORD = 'Jana96'
    MYSQL_HOST = 'localhost'
    MYSQL_DATABASE = 'ai_chatbot'
    db_connection_str = f'mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}/{MYSQL_DATABASE}'
    engine = create_engine(db_connection_str)
    print("Successfully connected to MySQL.")
except Exception as e:
    print(f"Error connecting to MySQL: {e}")
    sys.exit(1)

# --- Step 2: Read Data and Embeddings from MySQL ---
try:
    query = """
    SELECT product_id, title AS product_name, price AS product_price, product_color, rating AS product_rating, tags AS product_description, embedding_json
    FROM products;
    """
    products_df = pd.read_sql(query, engine)
    print(
        f"Successfully loaded {len(products_df)} products from the database.")
    # Process embeddings if the DataFrame is not empty
    if not products_df.empty:
        products_df['embedding'] = products_df['embedding_json'].apply(
            lambda x: json.loads(x))
        products_df = products_df.drop('embedding_json', axis=1)
        print("Embeddings loaded and processed successfully.")
except Exception as e:
    print(f"Error reading data from MySQL: {e}")
    products_df = pd.DataFrame()
    sys.exit(1)
# --- Step 3: Load the Models and Configure API ---

# Manually load the Transformer model
word_embedding_model = Transformer('sbert_model')

# Manually load the Pooling model
pooling_model = Pooling(word_embedding_model.get_word_embedding_dimension(),
                        pooling_mode='mean')

# Combine the modules into a SentenceTransformer model
model_embedding = SentenceTransformer(
    modules=[word_embedding_model, pooling_model])
print("Sentence Transformer model loaded successfully.")


try:
    GOOGLE_API_KEY = os.environ.get('GOOGLE_API_KEY')
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY environment variable not set.")
    genai.configure(api_key=GOOGLE_API_KEY)
    model_gemini = genai.GenerativeModel('models/gemini-1.5-flash')
    print("Gemini API configured successfully.")
except Exception as e:
    print(f"Error configuring Gemini API: {e}")
    # sys.exit(1)  # <-- CHANGE THIS LINE
    model_gemini = None

# --- Step 4: Define Core Functions ---


def get_product_recommendations(user_query, df, model):
    """
    Finds and filters the most relevant products based on a user's query.
    """
    query_embedding = model.encode(user_query, convert_to_tensor=True)
    product_embeddings = np.array(df['embedding'].tolist())
    similarities = cosine_similarity(
        query_embedding.reshape(1, -1), product_embeddings)
    top_n_indices = similarities.argsort()[0][::-1][:50]
    broad_results = df.iloc[top_n_indices].copy()

    filtered_results = broad_results
    query_lower = user_query.lower()

    clothing_synonyms = {'frock': 'dress', 'shirt': 'top'}
    for synonym, canonical in clothing_synonyms.items():
        if synonym in query_lower:
            query_lower = query_lower.replace(synonym, canonical)

    if 'dress' in query_lower:
        filtered_results = filtered_results[filtered_results['product_description'].str.contains(
            'dress', case=False, na=False)]

    colors_in_query = [color for color in filtered_results['product_color'].unique(
    ) if color in query_lower]
    if colors_in_query:
        filtered_results = filtered_results[filtered_results['product_color'].isin(
            colors_in_query)]

    if 'high rating' in query_lower or 'good rating' in query_lower:
        filtered_results = filtered_results[filtered_results['product_rating'] >= 4.0]

    if 'low price' in query_lower:
        filtered_results = filtered_results.sort_values(
            by='product_price', ascending=True)
    elif 'high price' in query_lower:
        filtered_results = filtered_results.sort_values(
            by='product_price', ascending=False)

    return filtered_results.head(5)


def format_products_for_llm(products_df):
    """
    Formats the DataFrame of recommended products into a clean string for the LLM.
    """
    if products_df.empty:
        return "No products found for this query."

    product_strings = []
    for index, row in products_df.iterrows():
        product_info = (
            f"Product Name: {row['product_name']}\n"
            f"Price: ${row['product_price']}\n"
            f"Color: {row['product_color']}\n"
            f"Rating: {row['product_rating']} out of 5\n"
            f"Description: {row['product_description']}\n"
            f"--------------------"
        )
        product_strings.append(product_info)

    return "\n".join(product_strings)


def get_chatbot_response(user_query, recommended_products_df):
 
    system_prompt = (
        "You are a friendly and helpful e-commerce chatbot assistant. "
        "Your task is to recommend products to the user based on the context provided below. "
        "Respond in a conversational tone. "
        "When you make a recommendation, mention the product name, price, and rating. "
        "If there are multiple products, present them as a clean, easy-to-read bullet point or numbered list. "
        "If the context does not contain relevant products, say you are sorry and ask the user to refine their search. "
        "If the user asks for types of products (e.g., 'what kinds of dresses'), provide a general summary of the categories found in the context, but do not list all the products. "
        "Do NOT mention that you are a chatbot or an AI. "
        "Do NOT invent or hallucinate product details that are not in the context."
    )

    products_context = format_products_for_llm(recommended_products_df)

    full_prompt = (
        f"{system_prompt}\n\n"
        f"Product Information (Context):\n"
        f"{products_context}\n\n"
        f"User Query: {user_query}"
    )

    # Make sure model_gemini is defined as a global variable.
    # If not, you may need to add 'global model_gemini' or pass it as an argument
    # (assuming you have already resolved the ImportError).
    response = model_gemini.generate_content(full_prompt)

    return response.text
