from typing import List, Dict, Optional
import numpy as np
import pandas as pd

from config import settings
from models import MovieRecommendation, RecommendationResponse
from services.data_loader import DataLoader
from services.embedding_service import EmbeddingService
from services.llm_service import LLMService


class RecommendationService:
    """Main service orchestrating the recommendation process"""
    
    def __init__(self):
        self.data_loader = DataLoader(
            movies_path=settings.MOVIES_METADATA_PATH,
            keywords_path=settings.KEYWORDS_PATH,
            credits_path=settings.CREDITS_PATH,
            ratings_path=settings.RATINGS_PATH
        )
        self.embedding_service = EmbeddingService()
        self.llm_service = LLMService()
        
        self.movies_df: Optional[pd.DataFrame] = None
        self.movie_embeddings: Optional[Dict[int, np.ndarray]] = None
        self.initialized = False
    
    async def initialize(self):
        """Load data and create embeddings"""
        if self.initialized:
            return
        
        # Load all movie data
        self.movies_df = self.data_loader.load_all()
        
        # Create embeddings for all movies
        self.movie_embeddings = await self.embedding_service.create_movie_embeddings(
            self.movies_df
        )
        
        self.initialized = True
        print("Recommendation service initialized!")
    
    def is_initialized(self) -> bool:
        return self.initialized
    
    async def get_recommendations(
        self,
        user_message: str,
        conversation_history: List[Dict[str, str]] = None
    ) -> RecommendationResponse:
        """
        Main recommendation pipeline:
        1. Extract keywords from user message
        2. Find similar movies using embeddings
        3. Get top 50 movies by rating
        4. Use RAG to recommend top 10
        """
        if conversation_history is None:
            conversation_history = []
        
        # Step 1: Extract keywords
        print(f"Extracting keywords from: {user_message}")
        keywords = await self.llm_service.extract_keywords(user_message, conversation_history)
        print(f"Extracted keywords: {keywords}")
        
        if not keywords:
            # If no keywords extracted, return error or default
            return RecommendationResponse(
                extracted_keywords=[],
                recommendations=[],
                explanation="I couldn't extract any keywords from your message. Could you tell me more about what kind of movies you're interested in?"
            )
        
        # Step 2: Find similar movies using embeddings
        print("Finding similar movies...")
        candidate_movies = await self._find_similar_movies(keywords, top_n=settings.TOP_N_CANDIDATES)
        print(f"Found {len(candidate_movies)} candidate movies")
        
        if not candidate_movies:
            return RecommendationResponse(
                extracted_keywords=keywords,
                recommendations=[],
                explanation="I couldn't find any movies matching your interests. Try describing what you're looking for in a different way."
            )
        
        # Step 3: Use RAG to get final recommendations
        print("Generating final recommendations...")
        llm_response = await self.llm_service.generate_final_recommendations(
            user_message=user_message,
            conversation_history=conversation_history,
            candidate_movies=candidate_movies,
            keywords=keywords,
            num_recommendations=settings.FINAL_RECOMMENDATIONS
        )
        
        # Step 4: Match LLM recommendations back to full movie data
        recommendations = self._create_recommendation_objects(
            llm_response.get('recommendations', []),
            candidate_movies
        )
        
        return RecommendationResponse(
            extracted_keywords=keywords,
            recommendations=recommendations,
            explanation=llm_response.get('explanation', '')
        )
    
    async def extract_keywords_from_message(self, user_message: str) -> List[str]:
        """Standalone keyword extraction"""
        return await self.llm_service.extract_keywords(user_message)
    
    async def _find_similar_movies(self, keywords: List[str], top_n: int = 50) -> List[Dict]:
        """
        Find movies similar to the given keywords using embeddings.
        
        Args:
            keywords: List of extracted keywords
            top_n: Number of top movies to return
            
        Returns:
            List of movie dictionaries
        """
        # Create query embedding from keywords
        query_text = ' '.join(keywords)
        query_embedding = await self.embedding_service.get_embedding(query_text)
        
        # Calculate similarity with all movies
        movie_ids = list(self.movie_embeddings.keys())
        embeddings_matrix = np.array([self.movie_embeddings[mid] for mid in movie_ids])
        
        similarities = self.embedding_service.cosine_similarity_batch(
            query_embedding,
            embeddings_matrix
        )
        
        # Get movie data with similarities
        movies_with_scores = []
        for movie_id, similarity in zip(movie_ids, similarities):
            movie_data = self.movies_df[self.movies_df['id'] == movie_id].iloc[0]
            
            movies_with_scores.append({
                'id': int(movie_id),
                'similarity': float(similarity),
                'rating': float(movie_data['combined_rating']),
                'vote_count': int(movie_data['vote_count'] + movie_data['user_rating_count']),
                'title': movie_data['title'],
                'year': str(int(movie_data['year'])) if pd.notna(movie_data['year']) else 'N/A',
                'overview': movie_data['overview'],
                'genres': movie_data['genres'],
                'keywords': movie_data['keywords'],
                'cast': movie_data['cast'],
                'director': movie_data['director']
            })
        
        # Sort by a combination of similarity and rating
        # Weight: 70% similarity, 30% rating (normalized)
        for movie in movies_with_scores:
            normalized_rating = movie['rating'] / 10.0  # Normalize to 0-1
            movie['combined_score'] = (0.7 * movie['similarity']) + (0.3 * normalized_rating)
        
        # Filter out movies with very low similarity (< 0.3)
        movies_with_scores = [m for m in movies_with_scores if m['similarity'] > 0.3]
        
        # Sort by combined score and minimum vote count
        movies_with_scores = sorted(
            movies_with_scores,
            key=lambda x: (x['vote_count'] > 10, x['combined_score']),  # Prioritize movies with more votes
            reverse=True
        )
        
        return movies_with_scores[:top_n]
    
    def _create_recommendation_objects(
        self,
        llm_recommendations: List[Dict],
        candidate_movies: List[Dict]
    ) -> List[MovieRecommendation]:
        """
        Create MovieRecommendation objects from LLM output.
        
        Args:
            llm_recommendations: List of recommendations from LLM
            candidate_movies: Full candidate movie data
            
        Returns:
            List of MovieRecommendation objects
        """
        recommendations = []
        
        # Create lookup dict for candidate movies
        movies_by_title = {}
        for movie in candidate_movies:
            key = f"{movie['title'].lower()}_{movie['year']}"
            movies_by_title[key] = movie
        
        for idx, llm_rec in enumerate(llm_recommendations, 1):
            # Try to match by title and year
            title = llm_rec.get('title', '')
            year = llm_rec.get('year', '')
            key = f"{title.lower()}_{year}"
            
            movie_data = movies_by_title.get(key)
            
            if not movie_data:
                # Try without year
                for candidate_key, candidate in movies_by_title.items():
                    if title.lower() in candidate_key:
                        movie_data = candidate
                        break
            
            if movie_data:
                recommendation = MovieRecommendation(
                    rank=idx,
                    title=movie_data['title'],
                    year=movie_data['year'],
                    overview=movie_data['overview'],
                    genres=movie_data['genres'],
                    cast=movie_data['cast'],
                    director=movie_data['director'],
                    rating=movie_data['rating'],
                    vote_count=movie_data['vote_count'],
                    keywords=movie_data['keywords'][:5],  # Top 5 keywords
                    reason=llm_rec.get('reason', '')
                )
                recommendations.append(recommendation)
        
        return recommendations


