from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uvicorn

from models import ChatMessage, KeywordResponse, MovieRecommendation, RecommendationResponse
from services.recommendation_service import RecommendationService
from config import settings

app = FastAPI(title="Movie Recommender API", version="1.0.0")

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Update this in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize recommendation service
recommendation_service = None


@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    global recommendation_service
    print("Loading movie data and initializing services...")
    recommendation_service = RecommendationService()
    await recommendation_service.initialize()
    print("Services initialized successfully!")


@app.get("/")
async def root():
    return {"message": "Movie Recommender API", "status": "running"}


@app.get("/health")
async def health_check():
    return {"status": "healthy", "movies_loaded": recommendation_service.is_initialized()}


@app.post("/api/chat", response_model=RecommendationResponse)
async def chat_recommendation(message: ChatMessage):
    """
    Main endpoint for chat-based movie recommendations.
    
    Process:
    1. Extract keywords from user message using LLM
    2. Find similar movies using embeddings
    3. Get top 50 movies by rating
    4. Use RAG to recommend top 10 movies
    """
    try:
        if not recommendation_service or not recommendation_service.is_initialized():
            raise HTTPException(status_code=503, detail="Service not initialized")
        
        result = await recommendation_service.get_recommendations(
            user_message=message.message,
            conversation_history=message.conversation_history
        )
        
        return result
    
    except Exception as e:
        print(f"Error in chat_recommendation: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")


@app.post("/api/extract-keywords", response_model=KeywordResponse)
async def extract_keywords(message: ChatMessage):
    """
    Standalone endpoint to extract keywords from user message.
    Useful for debugging or showing keywords to users.
    """
    try:
        if not recommendation_service or not recommendation_service.is_initialized():
            raise HTTPException(status_code=503, detail="Service not initialized")
        
        keywords = await recommendation_service.extract_keywords_from_message(message.message)
        
        return KeywordResponse(keywords=keywords)
    
    except Exception as e:
        print(f"Error in extract_keywords: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error extracting keywords: {str(e)}")


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)


