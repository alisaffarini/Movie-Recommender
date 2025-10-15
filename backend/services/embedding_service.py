from openai import AsyncOpenAI
import numpy as np
from typing import List, Dict
import asyncio
from functools import lru_cache

from config import settings


class EmbeddingService:
    """Service for generating and comparing embeddings"""
    
    def __init__(self):
        self.client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        self.model = settings.EMBEDDING_MODEL
        self.embedding_cache = {}
    
    async def get_embedding(self, text: str) -> np.ndarray:
        """
        Get embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            Numpy array of embedding vector
        """
        # Check cache
        if text in self.embedding_cache:
            return self.embedding_cache[text]
        
        try:
            response = await self.client.embeddings.create(
                model=self.model,
                input=text
            )
            
            embedding = np.array(response.data[0].embedding)
            
            # Cache the result
            if settings.USE_CACHE:
                self.embedding_cache[text] = embedding
            
            return embedding
            
        except Exception as e:
            print(f"Error getting embedding: {str(e)}")
            # Return zero vector as fallback
            return np.zeros(1536)  # Default dimension for text-embedding-3-small
    
    async def get_embeddings_batch(self, texts: List[str], batch_size: int = 100) -> List[np.ndarray]:
        """
        Get embeddings for multiple texts in batches.
        
        Args:
            texts: List of texts to embed
            batch_size: Number of texts to process in each batch
            
        Returns:
            List of numpy arrays
        """
        embeddings = []
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            # Check cache first
            batch_embeddings = []
            texts_to_fetch = []
            indices_to_fetch = []
            
            for idx, text in enumerate(batch):
                if text in self.embedding_cache:
                    batch_embeddings.append((idx, self.embedding_cache[text]))
                else:
                    texts_to_fetch.append(text)
                    indices_to_fetch.append(idx)
            
            # Fetch uncached embeddings
            if texts_to_fetch:
                try:
                    response = await self.client.embeddings.create(
                        model=self.model,
                        input=texts_to_fetch
                    )
                    
                    for idx, (text, emb_data) in enumerate(zip(texts_to_fetch, response.data)):
                        embedding = np.array(emb_data.embedding)
                        batch_idx = indices_to_fetch[idx]
                        batch_embeddings.append((batch_idx, embedding))
                        
                        # Cache
                        if settings.USE_CACHE:
                            self.embedding_cache[text] = embedding
                    
                except Exception as e:
                    print(f"Error getting batch embeddings: {str(e)}")
                    # Add zero vectors for failed embeddings
                    for idx in indices_to_fetch:
                        batch_embeddings.append((idx, np.zeros(1536)))
            
            # Sort by original index and extract embeddings
            batch_embeddings.sort(key=lambda x: x[0])
            embeddings.extend([emb for _, emb in batch_embeddings])
        
        return embeddings
    
    @staticmethod
    def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two vectors.
        
        Args:
            vec1: First vector
            vec2: Second vector
            
        Returns:
            Similarity score between 0 and 1
        """
        # Normalize vectors
        vec1_norm = vec1 / (np.linalg.norm(vec1) + 1e-10)
        vec2_norm = vec2 / (np.linalg.norm(vec2) + 1e-10)
        
        # Calculate cosine similarity
        similarity = np.dot(vec1_norm, vec2_norm)
        
        return float(similarity)
    
    @staticmethod
    def cosine_similarity_batch(query_vec: np.ndarray, vectors: np.ndarray) -> np.ndarray:
        """
        Calculate cosine similarity between a query vector and multiple vectors.
        
        Args:
            query_vec: Query vector (1D array)
            vectors: Matrix of vectors (2D array, each row is a vector)
            
        Returns:
            Array of similarity scores
        """
        # Normalize query vector
        query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
        
        # Normalize all vectors
        vectors_norm = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-10)
        
        # Calculate similarities
        similarities = np.dot(vectors_norm, query_norm)
        
        return similarities
    
    async def create_movie_embeddings(self, movies_df) -> Dict[int, np.ndarray]:
        """
        Create embeddings for all movies based on their keywords, genres, and overview.
        
        Args:
            movies_df: DataFrame with movie data
            
        Returns:
            Dictionary mapping movie ID to embedding vector
        """
        print("Creating movie embeddings...")
        
        movie_embeddings = {}
        texts_to_embed = []
        movie_ids = []
        
        for idx, row in movies_df.iterrows():
            movie_id = row['id']
            
            # Combine keywords, genres, and a portion of overview
            keywords = ' '.join(row.get('keywords', []))
            genres = ' '.join(row.get('genres', []))
            overview = row.get('overview', '')[:200]  # First 200 chars
            
            # Create combined text for embedding
            text = f"{keywords} {genres} {overview}"
            
            texts_to_embed.append(text)
            movie_ids.append(movie_id)
        
        # Get embeddings in batches
        print(f"Embedding {len(texts_to_embed)} movies...")
        embeddings = await self.get_embeddings_batch(texts_to_embed)
        
        # Map to movie IDs
        for movie_id, embedding in zip(movie_ids, embeddings):
            movie_embeddings[movie_id] = embedding
        
        print(f"Created embeddings for {len(movie_embeddings)} movies")
        
        return movie_embeddings


