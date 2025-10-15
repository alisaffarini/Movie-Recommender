# Movie Recommender Frontend

Simple, beautiful HTML/CSS/JavaScript chatbot interface for the Movie Recommender.

## 🚀 Quick Start

### Option 1: Direct File Open (Simple)
1. Just double-click `index.html` to open in your browser
2. **Note**: You may need to enable CORS on the backend or use Option 2

### Option 2: Local Server (Recommended)

#### Using Python:
```bash
cd frontend
python -m http.server 3000
```

#### Using Node.js (if you have it):
```bash
cd frontend
npx serve -p 3000
```

Then open: `http://localhost:3000`

## ✅ Before You Start

Make sure the backend is running:
```bash
cd backend
uvicorn main:app --reload
```

Backend should be at: `http://localhost:8000`

## 🎨 Features

- **Clean Chat Interface**: Natural conversation with the AI
- **Real-time Recommendations**: See movies as they're recommended
- **Beautiful Movie Cards**: Rich information including:
  - Movie title, year, and rating
  - Genres and cast
  - Personalized reasons for each recommendation
  - Overview and metadata
- **Keyword Display**: See what keywords the AI extracted from your message
- **Responsive Design**: Works on desktop and mobile
- **No Build Required**: Pure HTML/CSS/JavaScript

## 💡 Example Prompts

Try asking things like:

- "I love sci-fi movies with time travel and mind-bending plots"
- "Show me uplifting comedies with great chemistry between the leads"
- "I want something dark and atmospheric like Blade Runner"
- "Movies about friendship and coming of age"
- "Action movies with strong female protagonists"

## 🛠️ Configuration

To change the backend URL, edit line 269 in `index.html`:

```javascript
const API_BASE_URL = 'http://localhost:8000';
```

## 📱 Browser Compatibility

Works in all modern browsers:
- Chrome/Edge
- Firefox
- Safari

## 🐛 Troubleshooting

### "Cannot connect to backend"
- Make sure backend is running on port 8000
- Check if `http://localhost:8000/health` returns a response

### CORS Errors
- Use Option 2 (local server) instead of opening the file directly
- Backend already has CORS enabled for all origins

### Movies not showing
- Check browser console (F12) for errors
- Verify backend logs for any issues

## 📁 File Structure

```
frontend/
├── index.html      # Complete app (HTML + CSS + JavaScript)
└── README.md       # This file
```

That's it! No package.json, no node_modules, no build step needed.


