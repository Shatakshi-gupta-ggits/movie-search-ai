"""
MongoDB Atlas Data Insertion Script
Inserts movie data into MongoDB Atlas
"""

import pymongo
import os
from movie_search import MOVIES  # Import the movie data

# RECOMMENDED: Use environment variable for security
# Set this before running: set MONGODB_URI="mongodb+srv://user:password@..."
CONNECTION_STRING = os.getenv('MONGODB_URI') or "mongodb+srv://shatakshiworkspace_db_user:dhKFRez6GFGryFnR@cluster0.9h6z15e.mongodb.net/?appName=Cluster0"

# Check if connection string is set
if not os.getenv('MONGODB_URI'):
    print("⚠️  WARNING: Using hardcoded connection string. Set MONGODB_URI environment variable for security!")

def insert_movies():
    try:
        # Connect to MongoDB Atlas
        print("Connecting to MongoDB Atlas...")
        client = pymongo.MongoClient(CONNECTION_STRING)

        # Test the connection
        client.admin.command('ping')
        print("Connected successfully!")

        # Access database (will be created if it doesn't exist)
        db = client["movie_database"]

        # Access collection (will be created if it doesn't exist)
        collection = db["movies"]

        # Insert the movie data
        print(f"Inserting {len(MOVIES)} movies...")
        result = collection.insert_many(MOVIES)

        print(f"✅ Successfully inserted {len(result.inserted_ids)} movies into MongoDB Atlas!")
        print(f"📊 Database: {db.name}")
        print(f"📁 Collection: {collection.name}")

        # Optional: Create an index on title for faster searches
        collection.create_index("title")
        print("📈 Created index on 'title' field")

        # Close the connection
        client.close()
        print("🔌 Connection closed")

    except Exception as e:
        print(f"❌ Error: {e}")
        print("💡 Make sure your connection string is correct and IP whitelist includes your IP")

if __name__ == "__main__":
    insert_movies()