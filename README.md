# Movie Recommender System

A full-stack movie recommender system using AI-powered natural language conversations to provide personalized movie recommendations.

## Features

- 🤖 **Natural Language Interface**: Chat naturally about your movie preferences
- 🔍 **Intelligent Keyword Extraction**: LLM extracts relevant keywords from your conversation
- 🎯 **Semantic Search**: Uses embeddings to find movies matching your interests
- ⭐ **Smart Ranking**: Combines similarity scores with ratings to find the best matches
- 📊 **RAG-based Recommendations**: Final recommendations generated using Retrieval-Augmented Generation
- 🎬 **Rich Movie Data**: Includes genres, cast, directors, ratings, and keywords

## Architecture

### Backend Flow

1. **User Input** → User describes their movie interests in natural language
2. **Keyword Extraction** → GPT-4 extracts relevant keywords and themes
3. **Embedding Search** → Movie keywords are embedded and compared using cosine similarity
4. **Candidate Selection** → Top 50 movies retrieved based on similarity × rating score
5. **RAG Recommendation** → LLM analyzes candidates and user preferences to recommend top 10 movies

### Tech Stack

- **Backend**: FastAPI, Python 3.12+
- **AI/ML**: OpenAI GPT-4, OpenAI Embeddings
- **Data**: Pandas, NumPy
- **Dataset**: TMDB Movie Metadata + Ratings

## Setup

### Prerequisites

- Python 3.12+
- OpenAI API key

### Installation

1. **Clone or navigate to the project directory**

2. **Create a virtual environment** (if not already created):
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**:
   
   Windows:
   ```bash
   venv\Scripts\activate
   ```
   
   Mac/Linux:
   ```bash
   source venv/bin/activate
   ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

5. **Set up environment variables**:
   - Copy `.env.example` to `.env`
   - Add your OpenAI API key to `.env`:
     ```
     OPENAI_API_KEY=your_actual_api_key_here
     ```

### Running the Backend

1. **Navigate to the backend directory**:
   ```bash
   cd backend
   ```

2. **Start the server**:
   ```bash
   python main.py
   ```
   
   Or with uvicorn directly:
   ```bash
   uvicorn main:app --reload
   ```

3. **The API will be available at**: `http://localhost:8000`

4. **View API documentation**: `http://localhost:8000/docs`

## API Endpoints

### `POST /api/chat`

Main endpoint for getting movie recommendations.

**Request Body**:
```json
{
  "message": "I love sci-fi movies with time travel and mind-bending plots",
  "conversation_history": []
}
```

**Response**:
```json
{
  "extracted_keywords": ["sci-fi", "time travel", "mind-bending"],
  "recommendations": [
    {
      "rank": 1,
      "title": "Inception",
      "year": "2010",
      "overview": "...",
      "genres": ["Action", "Science Fiction", "Mystery"],
      "cast": ["Leonardo DiCaprio", "..."],
      "director": "Christopher Nolan",
      "rating": 8.3,
      "vote_count": 12000,
      "keywords": ["dream", "subconscious", "..."],
      "reason": "Perfect match for mind-bending sci-fi with complex plot"
    }
  ],
  "explanation": "These movies feature complex time mechanics and thought-provoking narratives..."
}
```

### `POST /api/extract-keywords`

Extract keywords from a message (for debugging/testing).

**Request Body**:
```json
{
  "message": "I want something dark and atmospheric with great cinematography"
}
```

**Response**:
```json
{
  "keywords": ["dark", "atmospheric", "cinematography", "visual"]
}
```

### `GET /health`

Check service health and initialization status.

## Data Files

The system uses the following CSV files (should be in the root directory):

- `movies_metadata.csv` - Movie information (title, overview, genres, etc.)
- `keywords.csv` - Movie keywords
- `credits.csv` - Cast and crew information
- `ratings_small.csv` - User ratings

## Configuration

Edit `.env` file to customize:

- `LLM_MODEL` - OpenAI model for text generation (default: gpt-4o-mini)
- `EMBEDDING_MODEL` - OpenAI embedding model (default: text-embedding-3-small)
- `TOP_N_CANDIDATES` - Number of movies to retrieve before final selection (default: 50)
- `FINAL_RECOMMENDATIONS` - Number of final recommendations (default: 10)
- `USE_CACHE` - Enable embedding caching (default: True)

## Development

### Project Structure

```
movie_recommender/
├── backend/
│   ├── main.py                 # FastAPI application
│   ├── models.py               # Pydantic models
│   ├── config.py               # Configuration
│   └── services/
│       ├── data_loader.py      # CSV data loading and preprocessing
│       ├── embedding_service.py # Embedding generation and similarity
│       ├── llm_service.py      # LLM interactions
│       └── recommendation_service.py # Main recommendation logic
├── *.csv                       # Movie datasets
├── requirements.txt
├── .env
└── README.md
```

### Testing

Start the server and test endpoints:

```bash
# Test health check
curl http://localhost:8000/health

# Test keyword extraction
curl -X POST http://localhost:8000/api/extract-keywords \
  -H "Content-Type: application/json" \
  -d '{"message": "I love action movies with superheroes"}'

# Test recommendations
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "I want a feel-good comedy with great chemistry between leads"}'
```

Or use the interactive API docs at `http://localhost:8000/docs`

## Notes

- First startup will take a few minutes to load movie data and generate embeddings
- Embeddings are cached to improve performance on subsequent requests
- The system uses ~45,000 movies from the dataset
- Minimum vote count filtering ensures quality recommendations

## Future Enhancements

- Frontend chatbot interface
- User preference learning over multiple sessions
- Multi-language support
- More sophisticated ranking algorithms
- Movie poster images
- Watch provider information

## License

MIT


