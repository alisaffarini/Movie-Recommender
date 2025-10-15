import pandas as pd
import json
from typing import Dict, List, Optional
from pathlib import Path
import ast


class DataLoader:
    """Load and preprocess movie data from CSV files"""
    
    def __init__(self, movies_path: Path, keywords_path: Path, credits_path: Path, ratings_path: Path):
        self.movies_path = movies_path
        self.keywords_path = keywords_path
        self.credits_path = credits_path
        self.ratings_path = ratings_path
        
        self.movies_df: Optional[pd.DataFrame] = None
        self.keywords_df: Optional[pd.DataFrame] = None
        self.credits_df: Optional[pd.DataFrame] = None
        self.ratings_df: Optional[pd.DataFrame] = None
        self.combined_df: Optional[pd.DataFrame] = None
    
    def load_all(self) -> pd.DataFrame:
        """Load and combine all datasets"""
        print("Loading movies metadata...")
        self._load_movies()
        
        print("Loading keywords...")
        self._load_keywords()
        
        print("Loading credits...")
        self._load_credits()
        
        print("Loading ratings...")
        self._load_ratings()
        
        print("Combining datasets...")
        self._combine_datasets()
        
        print(f"Total movies loaded: {len(self.combined_df)}")
        return self.combined_df
    
    def _load_movies(self):
        """Load movies metadata"""
        # Read CSV, handling bad lines
        self.movies_df = pd.read_csv(
            self.movies_path,
            low_memory=False,
            on_bad_lines='skip'
        )
        
        # Convert id to numeric, drop invalid rows
        self.movies_df['id'] = pd.to_numeric(self.movies_df['id'], errors='coerce')
        self.movies_df = self.movies_df.dropna(subset=['id'])
        self.movies_df['id'] = self.movies_df['id'].astype(int)
        
        # Parse genres from JSON string
        self.movies_df['genres'] = self.movies_df['genres'].apply(self._parse_json_list)
        
        # Extract year from release_date
        self.movies_df['year'] = pd.to_datetime(
            self.movies_df['release_date'], 
            errors='coerce'
        ).dt.year.astype('Int64')
        
        # Fill missing values
        self.movies_df['overview'] = self.movies_df['overview'].fillna('')
        self.movies_df['vote_average'] = pd.to_numeric(
            self.movies_df['vote_average'], 
            errors='coerce'
        ).fillna(0)
        self.movies_df['vote_count'] = pd.to_numeric(
            self.movies_df['vote_count'], 
            errors='coerce'
        ).fillna(0)
    
    def _load_keywords(self):
        """Load keywords"""
        self.keywords_df = pd.read_csv(self.keywords_path)
        self.keywords_df['id'] = pd.to_numeric(self.keywords_df['id'], errors='coerce')
        self.keywords_df = self.keywords_df.dropna(subset=['id'])
        self.keywords_df['id'] = self.keywords_df['id'].astype(int)
        
        # Parse keywords from JSON string
        self.keywords_df['keywords'] = self.keywords_df['keywords'].apply(self._parse_json_list)
    
    def _load_credits(self):
        """Load credits (cast and crew)"""
        self.credits_df = pd.read_csv(self.credits_path)
        self.credits_df['id'] = pd.to_numeric(self.credits_df['id'], errors='coerce')
        self.credits_df = self.credits_df.dropna(subset=['id'])
        self.credits_df['id'] = self.credits_df['id'].astype(int)
        
        # Parse cast and crew
        self.credits_df['cast'] = self.credits_df['cast'].apply(
            lambda x: self._parse_cast(x, max_actors=5)
        )
        self.credits_df['director'] = self.credits_df['crew'].apply(self._parse_director)
    
    def _load_ratings(self):
        """Load ratings and compute average rating per movie"""
        self.ratings_df = pd.read_csv(self.ratings_path)
        
        # Group by movieId and calculate mean rating and count
        ratings_agg = self.ratings_df.groupby('movieId').agg({
            'rating': ['mean', 'count']
        }).reset_index()
        
        ratings_agg.columns = ['id', 'user_rating_avg', 'user_rating_count']
        self.ratings_df = ratings_agg
    
    def _combine_datasets(self):
        """Combine all datasets into one DataFrame"""
        # Start with movies
        combined = self.movies_df.copy()
        
        # Merge keywords
        combined = combined.merge(
            self.keywords_df[['id', 'keywords']], 
            on='id', 
            how='left'
        )
        combined['keywords'] = combined['keywords'].apply(
            lambda x: x if isinstance(x, list) else []
        )
        
        # Merge credits
        combined = combined.merge(
            self.credits_df[['id', 'cast', 'director']], 
            on='id', 
            how='left'
        )
        combined['cast'] = combined['cast'].apply(
            lambda x: x if isinstance(x, list) else []
        )
        combined['director'] = combined['director'].fillna('')
        
        # Merge ratings
        combined = combined.merge(
            self.ratings_df, 
            on='id', 
            how='left'
        )
        combined['user_rating_avg'] = combined['user_rating_avg'].fillna(0)
        combined['user_rating_count'] = combined['user_rating_count'].fillna(0)
        
        # Create a combined rating score (weighted average of vote_average and user ratings)
        combined['combined_rating'] = combined.apply(
            lambda row: self._calculate_combined_rating(
                row['vote_average'], 
                row['vote_count'],
                row['user_rating_avg'],
                row['user_rating_count']
            ),
            axis=1
        )
        
        # Select and rename relevant columns
        self.combined_df = combined[[
            'id', 'title', 'year', 'overview', 'genres', 'keywords',
            'cast', 'director', 'vote_average', 'vote_count',
            'user_rating_avg', 'user_rating_count', 'combined_rating'
        ]]
        
        # Filter out movies with no overview or title
        self.combined_df = self.combined_df[
            (self.combined_df['title'].notna()) & 
            (self.combined_df['overview'].str.len() > 0)
        ]
        
        # OPTIMIZATION: Use only top movies by vote count to reduce dataset size
        # This significantly speeds up embedding generation
        print(f"Total movies before filtering: {len(self.combined_df)}")
        
        # Keep movies with at least 20 total votes and sort by combined rating
        self.combined_df = self.combined_df[
            (self.combined_df['vote_count'] + self.combined_df['user_rating_count']) >= 20
        ]
        
        # Sort by a quality score and keep top 5000 movies
        self.combined_df['quality_score'] = (
            self.combined_df['combined_rating'] * 
            (self.combined_df['vote_count'] + self.combined_df['user_rating_count']).apply(lambda x: min(x, 1000))
        )
        self.combined_df = self.combined_df.nlargest(5000, 'quality_score')
        self.combined_df = self.combined_df.drop('quality_score', axis=1)
        
        print(f"Using top {len(self.combined_df)} high-quality movies")
    
    @staticmethod
    def _parse_json_list(json_str, key='name') -> List[str]:
        """Parse JSON string and extract list of names"""
        try:
            if pd.isna(json_str) or json_str == '':
                return []
            
            data = ast.literal_eval(json_str)
            if isinstance(data, list):
                return [item.get(key, '') for item in data if isinstance(item, dict)]
            return []
        except:
            return []
    
    @staticmethod
    def _parse_cast(cast_str, max_actors=5) -> List[str]:
        """Parse cast JSON and return top actors"""
        try:
            if pd.isna(cast_str) or cast_str == '':
                return []
            
            cast = ast.literal_eval(cast_str)
            if isinstance(cast, list):
                # Sort by order and get names
                cast_sorted = sorted(cast, key=lambda x: x.get('order', 999))
                return [actor.get('name', '') for actor in cast_sorted[:max_actors]]
            return []
        except:
            return []
    
    @staticmethod
    def _parse_director(crew_str) -> str:
        """Parse crew JSON and extract director"""
        try:
            if pd.isna(crew_str) or crew_str == '':
                return ''
            
            crew = ast.literal_eval(crew_str)
            if isinstance(crew, list):
                for member in crew:
                    if isinstance(member, dict) and member.get('job') == 'Director':
                        return member.get('name', '')
            return ''
        except:
            return ''
    
    @staticmethod
    def _calculate_combined_rating(vote_avg, vote_count, user_avg, user_count, min_votes=5):
        """
        Calculate a weighted combined rating.
        Gives more weight to ratings with more votes.
        """
        total_votes = vote_count + user_count
        
        if total_votes < min_votes:
            return 0
        
        if user_count > 0 and vote_count > 0:
            # Weighted average
            combined = (vote_avg * vote_count + user_avg * user_count) / total_votes
        elif user_count > 0:
            combined = user_avg
        elif vote_count > 0:
            combined = vote_avg
        else:
            combined = 0
        
        return combined


