from pydantic import BaseModel
from typing import List, Optional, Dict, Any


class ChatMessage(BaseModel):
    message: str
    conversation_history: Optional[List[Dict[str, str]]] = []


class KeywordResponse(BaseModel):
    keywords: List[str]


class MovieRecommendation(BaseModel):
    rank: int
    title: str
    year: Optional[str] = None
    overview: str
    genres: List[str]
    cast: List[str]
    director: Optional[str] = None
    rating: float
    vote_count: int
    keywords: List[str]
    reason: str  # Why this movie was recommended


class RecommendationResponse(BaseModel):
    extracted_keywords: List[str]
    recommendations: List[MovieRecommendation]
    explanation: str  # Overall explanation from the LLM


