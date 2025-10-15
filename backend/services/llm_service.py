from openai import AsyncOpenAI
from typing import List, Dict, Optional
import json

from config import settings


class LLMService:
    """Service for interacting with OpenAI LLM"""
    
    def __init__(self):
        self.client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        self.model = settings.LLM_MODEL
    
    async def extract_keywords(self, user_message: str, conversation_history: List[Dict[str, str]] = None) -> List[str]:
        """
        Extract movie-related keywords from user message.
        
        Args:
            user_message: User's current message
            conversation_history: Previous conversation context
            
        Returns:
            List of extracted keywords
        """
        system_prompt = """You are a movie recommendation assistant. Your task is to extract relevant keywords from the user's message that can be used to search for movies.

Extract keywords related to:
- Themes (e.g., "adventure", "romance", "coming of age", "revenge")
- Moods (e.g., "dark", "uplifting", "suspenseful", "funny")
- Settings (e.g., "space", "medieval", "future", "high school")
- Elements (e.g., "time travel", "superhero", "heist", "friendship")
- Genres (e.g., "sci-fi", "horror", "comedy", "drama")
- Specific topics or subjects mentioned

Return ONLY a JSON array of keywords, nothing else. Example: ["space", "adventure", "exploration", "future"]

Keep keywords concise (1-3 words max) and relevant for movie searches."""

        messages = [{"role": "system", "content": system_prompt}]
        
        # Add conversation history if available
        if conversation_history:
            messages.extend(conversation_history[-5:])  # Last 5 messages for context
        
        messages.append({"role": "user", "content": user_message})
        
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.3,
                max_tokens=200
            )
            
            content = response.choices[0].message.content.strip()
            
            # Parse JSON response
            keywords = json.loads(content)
            
            if isinstance(keywords, list):
                return [str(k).lower().strip() for k in keywords if k]
            
            return []
            
        except json.JSONDecodeError as e:
            print(f"Failed to parse keywords JSON: {content}")
            # Fallback: try to extract words from response
            return self._fallback_keyword_extraction(content)
        except Exception as e:
            print(f"Error extracting keywords: {str(e)}")
            return []
    
    async def generate_final_recommendations(
        self, 
        user_message: str,
        conversation_history: List[Dict[str, str]],
        candidate_movies: List[Dict],
        keywords: List[str],
        num_recommendations: int = 10
    ) -> Dict:
        """
        Use RAG to generate final movie recommendations with explanations.
        
        Args:
            user_message: User's current message
            conversation_history: Previous conversation
            candidate_movies: List of candidate movies (top 50 from similarity search)
            keywords: Extracted keywords
            num_recommendations: Number of final recommendations to return
            
        Returns:
            Dictionary with recommendations and explanations
        """
        # Prepare movie information
        movies_info = self._format_movies_for_prompt(candidate_movies)
        
        system_prompt = f"""You are an expert movie recommendation assistant. Based on the user's preferences and the following candidate movies, recommend the top {num_recommendations} movies that best match what the user is looking for.

For each recommendation, provide:
1. The movie title and year
2. A brief, personalized reason why this movie matches the user's interests

Consider:
- The user's stated preferences and interests
- Movie ratings and popularity
- Thematic relevance
- Genre preferences
- Mood and tone

Respond with ONLY a JSON object in this exact format:
{{
  "recommendations": [
    {{
      "title": "Movie Title",
      "year": "YYYY",
      "reason": "Brief explanation of why this movie matches user preferences"
    }}
  ],
  "explanation": "A brief overall explanation of why these movies were chosen"
}}

Be concise and enthusiastic. Focus on what makes each movie relevant to the user's specific interests."""

        user_prompt = f"""User's interests: {user_message}

Extracted keywords: {', '.join(keywords)}

Candidate Movies:
{movies_info}

Please recommend the top {num_recommendations} movies from these candidates."""

        messages = [{"role": "system", "content": system_prompt}]
        
        # Add relevant conversation history
        if conversation_history:
            messages.extend(conversation_history[-3:])
        
        messages.append({"role": "user", "content": user_prompt})
        
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=2000
            )
            
            content = response.choices[0].message.content.strip()
            
            # Parse JSON response
            result = json.loads(content)
            
            return result
            
        except json.JSONDecodeError as e:
            print(f"Failed to parse recommendations JSON: {content}")
            # Return a basic structure
            return {
                "recommendations": [],
                "explanation": "Error generating recommendations"
            }
        except Exception as e:
            print(f"Error generating recommendations: {str(e)}")
            return {
                "recommendations": [],
                "explanation": f"Error: {str(e)}"
            }
    
    def _format_movies_for_prompt(self, movies: List[Dict]) -> str:
        """Format movie data for the LLM prompt"""
        formatted = []
        
        for i, movie in enumerate(movies, 1):
            genres = ', '.join(movie.get('genres', []))
            cast = ', '.join(movie.get('cast', [])[:3])
            keywords_str = ', '.join(movie.get('keywords', [])[:5])
            
            movie_text = f"{i}. {movie['title']} ({movie.get('year', 'N/A')})\n"
            movie_text += f"   Genres: {genres}\n"
            movie_text += f"   Cast: {cast}\n"
            if movie.get('director'):
                movie_text += f"   Director: {movie['director']}\n"
            movie_text += f"   Rating: {movie.get('rating', 0):.1f}/10\n"
            movie_text += f"   Keywords: {keywords_str}\n"
            movie_text += f"   Overview: {movie.get('overview', '')[:150]}...\n"
            
            formatted.append(movie_text)
        
        return '\n'.join(formatted)
    
    @staticmethod
    def _fallback_keyword_extraction(text: str) -> List[str]:
        """Fallback method to extract keywords if JSON parsing fails"""
        # Remove common JSON characters
        text = text.replace('[', '').replace(']', '').replace('"', '').replace("'", "")
        
        # Split by commas and clean
        keywords = [k.strip().lower() for k in text.split(',')]
        
        # Filter out empty and very long keywords
        keywords = [k for k in keywords if k and len(k) < 30]
        
        return keywords[:10]  # Limit to 10 keywords


