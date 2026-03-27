"""
Semantic Search Engine for Movie Plots
Demonstrates Vector Embeddings, Cosine Similarity, and Semantic Search
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Try to import sentence-transformers with error handling
try:
    from sentence_transformers import SentenceTransformer
    print("✓ Sentence Transformers imported successfully")
except ImportError:
    print("❌ Please install sentence-transformers: pip install sentence-transformers")
    exit(1)

# --- 1. Sample Data ---
print("\n📊 Loading sample movie data...")
data = {
    "title": [
        "Inception", "The Matrix", "Interstellar", "The Prestige",
        "The Dark Knight", "Memento", "Toy Story", "Finding Nemo",
        "The Godfather", "The Shawshank Redemption"
    ],
    "plot": [
        "A thief who steals corporate secrets through the use of dream-sharing technology is given the inverse task of planting an idea into a CEO's mind.",
        "A computer hacker learns from mysterious rebels about the true nature of his reality and his role in the war against its controllers.",
        "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival.",
        "Two stage magicians engage in a bitter, competitive feud to create the ultimate illusion. Their obsession destroys their lives.",
        "Batman faces the Joker, a criminal mastermind who seeks to plunge Gotham City into anarchy.",
        "A man with short-term memory loss uses notes and tattoos to hunt for the man he thinks killed his wife, navigating a non-linear narrative.",
        "A cowboy doll is profoundly threatened and jealous when a new spaceman action figure supplants him as top toy in a boy's room.",
        "After his son is captured in the Great Barrier Reef and taken to Sydney, a timid clownfish sets out on a journey to bring him home.",
        "The aging patriarch of an organized crime dynasty transfers control of his clandestine empire to his reluctant youngest son.",
        "Two imprisoned men bond over a number of years, finding solace and eventual redemption through acts of common decency."
    ]
}
df = pd.DataFrame(data)
print(f"✓ Loaded {len(df)} movies")

# --- 2. Create Embeddings ---
print("\n🔄 Loading embedding model (this may take a moment on first run)...")
try:
    # Load a pre-trained Sentence Transformer model
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("✓ Model loaded successfully")
    
    # Create embeddings for all movie plots
    print("📝 Creating embeddings for movie plots...")
    plot_embeddings = model.encode(df['plot'].tolist(), show_progress_bar=True)
    print(f"✓ Embeddings created! Shape: {plot_embeddings.shape}")
    
except Exception as e:
    print(f"❌ Error creating embeddings: {e}")
    exit(1)

# --- 3. Semantic Search Function ---
def semantic_search(query, embeddings, df, top_k=3):
    """ 
    Performs semantic search on movie plots.
    
    Args:
        query: The user's search string
        embeddings: Pre-computed embeddings for all documents
        df: DataFrame containing original data
        top_k: Number of top results to return
    
    Returns:
        DataFrame with top_k results and similarity scores
    """
    # Create embedding for the query
    query_embedding = model.encode([query])
    
    # Calculate cosine similarity between query and all documents
    similarities = cosine_similarity(query_embedding, embeddings).flatten()
    
    # Get top_k indices
    top_k_indices = similarities.argsort()[-top_k:][::-1]
    
    # Prepare results
    results = []
    for idx in top_k_indices:
        results.append({
            "title": df.iloc[idx]['title'],
            "plot": df.iloc[idx]['plot'][:150] + "...",  # Truncate long plots
            "similarity_score": round(similarities[idx], 4)
        })
    
    return pd.DataFrame(results)

# --- 4. Interactive Search Demo ---
print("\n" + "="*60)
print("🔍 SEMANTIC SEARCH DEMO")
print("="*60)
print("\nThis search understands MEANING, not just keywords!")
print("Example: Searching 'time travel' might return 'Inception' even without the word 'time'\n")

# Example queries that demonstrate semantic understanding
test_queries = [
    "a movie about time travel and mind games",
    "a movie about artificial intelligence and virtual reality",
    "a story about a father searching for his lost child",
    "a gangster family drama",
    "a movie about memory loss and revenge"  # Additional interesting query
]

for i, query in enumerate(test_queries, 1):
    print(f"\n{'='*60}")
    print(f"QUERY {i}: '{query}'")
    print('='*60)
    
    results = semantic_search(query, plot_embeddings, df)
    print(results.to_string(index=False))
    
    # Add explanation of why the top result matches
    print(f"\n💡 Insight: The top result '{results.iloc[0]['title']}' matches because:")
    if query == "a movie about time travel and mind games":
        print("   - 'Inception' deals with dream technology (mind games) and manipulated time perception")
    elif query == "a movie about artificial intelligence and virtual reality":
        print("   - 'The Matrix' is fundamentally about AI-controlled virtual reality")
    elif query == "a story about a father searching for his lost child":
        print("   - 'Finding Nemo' is literally about a father searching for his son")
    elif query == "a gangster family drama":
        print("   - 'The Godfather' is the quintessential gangster family drama")
    elif query == "a movie about memory loss and revenge":
        print("   - 'Memento' directly deals with memory loss and revenge")

print("\n" + "="*60)
print("✅ DEMO COMPLETE")
print("="*60)
print("\n🎯 KEY TAKEAWAYS:")
print("1. Vector Embeddings convert text to numbers that capture meaning")
print("2. Cosine Similarity measures conceptual closeness between texts")
print("3. Semantic Search finds relevant results even without keyword matches")