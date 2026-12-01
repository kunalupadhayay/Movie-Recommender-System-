import os
import html
import pickle
import requests
import streamlit as st
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# - PAGE CONFIG 
st.set_page_config(
    page_title="Movie Recommender System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}

.stApp {
    background: radial-gradient(circle at 20% 0%, #1b1f33 0%, #0E1117 45%);
}

.hero {
    text-align: center;
    padding: 28px 10px 8px 10px;
}
.hero h1 {
    font-size: 3rem;
    font-weight: 800;
    margin: 0;
    background: linear-gradient(90deg, #FF4B4B, #FF9A44, #FFD700);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero p {
    color: #A9B0C3;
    font-size: 1.1rem;
    margin-top: 6px;
}

.stButton > button {
    background: linear-gradient(90deg, #FF4B4B, #FF7A45);
    color: white;
    border-radius: 10px;
    padding: 10px 28px;
    font-weight: 700;
    border: none;
    width: 100%;
    transition: transform .15s ease, box-shadow .15s ease;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(255, 75, 75, .35);
    color: white;
}

.section-title {
    font-size: 1.5rem;
    font-weight: 700;
    color: #fff;
    margin: 26px 0 12px 0;
    padding-left: 12px;
    border-left: 5px solid #FF4B4B;
}

.selected {
    display: flex;
    flex-wrap: wrap;
    gap: 26px;
    padding: 26px;
    border-radius: 18px;
    border: 1px solid #2A2E3F;
    background-size: cover;
    background-position: center;
    box-shadow: 0 12px 40px rgba(0, 0, 0, .45);
}
.selected img {
    width: 220px;
    border-radius: 14px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, .6);
}
.selected .info {
    flex: 1;
    min-width: 260px;
}
.selected h2 {
    margin: 0 0 4px 0;
    color: #fff;
    font-size: 2rem;
}
.tagline {
    color: #FFB4B4;
    font-style: italic;
    margin-bottom: 12px;
}
.overview {
    color: #E3E6F0;
    line-height: 1.6;
    margin-top: 14px;
}
.meta {
    color: #C9CEDD;
    margin: 8px 0;
}

.chip {
    display: inline-block;
    padding: 3px 12px;
    margin: 0 6px 6px 0;
    border-radius: 999px;
    background: rgba(255, 75, 75, .15);
    border: 1px solid rgba(255, 75, 75, .5);
    color: #FFB4B4;
    font-size: .8rem;
}
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 8px;
    background: rgba(255, 215, 0, .15);
    color: #FFD700;
    font-weight: 700;
    font-size: .9rem;
}

.movie-card {
    background: #1A1D29;
    border: 1px solid #2A2E3F;
    border-radius: 14px;
    padding: 10px;
    height: 100%;
    transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease;
}
.movie-card:hover {
    transform: translateY(-6px);
    border-color: #FF4B4B;
    box-shadow: 0 14px 30px rgba(255, 75, 75, .25);
}
.movie-card img {
    width: 100%;
    border-radius: 10px;
    display: block;
}
.no-poster {
    width: 100%;
    aspect-ratio: 2 / 3;
    border-radius: 10px;
    background: #242838;
    color: #7C8399;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    font-size: .9rem;
}
.movie-title {
    font-size: 1rem;
    font-weight: 700;
    color: #fff;
    margin: 10px 0 6px 0;
    min-height: 2.6em;
    line-height: 1.3;
}
.match-bar {
    height: 6px;
    border-radius: 6px;
    background: #2A2E3F;
    margin-top: 10px;
    overflow: hidden;
}
.match-fill {
    height: 100%;
    background: linear-gradient(90deg, #FF4B4B, #FFD700);
}
.match-text {
    color: #A9B0C3;
    font-size: .78rem;
    margin-top: 4px;
}

.footer {
    text-align: center;
    color: #7C8399;
    padding: 30px 0 10px 0;
    font-size: .85rem;
}
</style>
""", unsafe_allow_html=True)


def compact(markup: str) -> str:
    """HTML ko ek line mein karta hai taaki markdown usse code-block na samjhe."""
    return "".join(line.strip() for line in markup.splitlines())


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
MODEL_DIR = os.path.join(PROJECT_DIR, "Model")

MOVIE_FILE = os.path.join(MODEL_DIR, "movie_list.pkl")
SIMILARITY_FILE = os.path.join(MODEL_DIR, "similarity.pkl")

 
@st.cache_resource(show_spinner="Model load ho raha hai...")
def load_model():
    with open(MOVIE_FILE, "rb") as file:
        movies_data = pickle.load(file)

    with open(SIMILARITY_FILE, "rb") as file:
        similarity_data = pickle.load(file)

    return movies_data, similarity_data


try:
    movies, similarity = load_model()

except FileNotFoundError as error:
    st.error(f"Model file nahi mili: {error.filename}")
    st.info(
        "Check karo ki movie_list.pkl aur similarity.pkl "
        "dono project ke Model folder mein hain."
    )
    st.stop()

except Exception as error:
    st.error(f"Model load karne mein error: {error}")
    st.stop()


API_KEY = os.getenv("TMDB_API_KEY", "ff32f830bd7c8d2984f255c94f2e7e63")
BASE_URL = "https://api.themoviedb.org/3"
IMAGE_URL = "https://image.tmdb.org/t/p"


@st.cache_resource
def get_session():
    """Ek hi Session reuse hoga, retry + backoff ke saath."""
    session = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=1,  # 1s, 2s, 4s, 8s
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=5, pool_maxsize=5)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    return session


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_movie_details_cached(movie_id):
    """Sirf successful response cache hota hai (exception par cache nahi hota)."""
    response = get_session().get(
        f"{BASE_URL}/movie/{movie_id}",
        params={"api_key": API_KEY, "language": "en-US"},
        timeout=(5, 15),
    )

    if response.status_code == 404:
        return {}  

    response.raise_for_status()
    data = response.json()

    if not data.get("id"):
        return {}

    return data


def fetch_movie_details(movie_id):
    try:
        data = _fetch_movie_details_cached(int(movie_id))
        return data or None

    except (requests.RequestException, ValueError, TypeError) as error:
        print(f"TMDB API error for movie ID {movie_id}: {error}")
        return None


def poster_url(details):
    path = (details or {}).get("poster_path")
    return f"{IMAGE_URL}/w500{path}" if path else None


def backdrop_url(details):
    path = (details or {}).get("backdrop_path")
    return f"{IMAGE_URL}/w1280{path}" if path else None


def recommend(movie_title, count=5):
    try:
        matching_movies = movies[
            movies["title"].astype(str) == str(movie_title)
        ]

        if matching_movies.empty:
            st.warning("Selected movie dataset mein nahi mili.")
            return []

        movie_index = matching_movies.index[0]

        if movie_index >= len(similarity):
            st.error(
                "Movie dataset aur similarity matrix match nahi karte. "
                "Notebook se model files dobara generate karo."
            )
            return []

        distances = sorted(
            enumerate(similarity[movie_index]),
            key=lambda item: item[1],
            reverse=True
        )

        recommendations = []

        for index, score in distances:
            if index == movie_index:
                continue

            if index >= len(movies):
                continue

            row = movies.iloc[index]
            movie_id = row.get("movie_id")

            if movie_id is None:
                continue

            recommendations.append({
                "title": row["title"],
                "movie_id": movie_id,
                "score": float(score)
            })

            if len(recommendations) == count:
                break

        return recommendations

    except Exception as error:
        st.error(f"Recommendation error: {error}")
        return []


def genre_chips(details):
    genres = (details or {}).get("genres") or []
    return "".join(
        f"<span class='chip'>{html.escape(g.get('name', ''))}</span>"
        for g in genres
    )


def rating_badge(details):
    rating = (details or {}).get("vote_average")

    if isinstance(rating, (int, float)) and rating > 0:
        return f"<span class='badge'>⭐ {rating:.1f}</span>"

    return "<span class='badge'>⭐ NR</span>"


def selected_movie_html(title, details):
    poster = poster_url(details)
    backdrop = backdrop_url(details)

    if backdrop:
        background = (
            "background-image: linear-gradient(90deg, rgba(14,17,23,.97) 30%, "
            f"rgba(14,17,23,.75)), url('{backdrop}');"
        )
    else:
        background = "background: #1A1D29;"

    img = (
        f"<img src='{poster}' alt='poster'>"
        if poster
        else "<div class='no-poster' style='width:220px'>🎬<br>Poster unavailable</div>"
    )

    if details:
        year = (details.get("release_date") or "")[:4] or "N/A"
        runtime = details.get("runtime")
        runtime_text = f" &nbsp;•&nbsp; ⏱ {runtime} min" if runtime else ""
        votes = details.get("vote_count")
        votes_text = f" &nbsp;({votes:,} votes)" if votes else ""
        tagline = details.get("tagline")
        tagline_html = (
            f"<div class='tagline'>“{html.escape(tagline)}”</div>" if tagline else ""
        )
        overview = html.escape(details.get("overview") or "No overview available.")

        body = f"""
            {tagline_html}
            <div>{genre_chips(details)}</div>
            <div class='meta'>{rating_badge(details)}{votes_text}
            &nbsp;•&nbsp; 📅 {year}{runtime_text}</div>
            <div class='overview'>{overview}</div>
        """
    else:
        body = (
            "<div class='overview'>Movie details fetch nahi ho paaye. "
            "Internet connection ya TMDB API key check karo.</div>"
        )

    return compact(f"""
        <div class='selected' style="{background}">
            {img}
            <div class='info'>
                <h2>{html.escape(str(title))}</h2>
                {body}
            </div>
        </div>
    """)


def movie_card_html(movie, details, show_match):
    title = html.escape(str(movie["title"]))
    poster = poster_url(details)

    img = (
        f"<img src='{poster}' alt='{title}' loading='lazy'>"
        if poster
        else "<div class='no-poster'>🎬<br>Poster unavailable</div>"
    )

    year = ((details or {}).get("release_date") or "")[:4]
    year_html = f" <span style='color:#7C8399'>{year}</span>" if year else ""

    match_html = ""
    if show_match:
        pct = max(0, min(100, round(movie["score"] * 100)))
        match_html = (
            f"<div class='match-bar'><div class='match-fill' style='width:{pct}%'></div></div>"
            f"<div class='match-text'>{pct}% match</div>"
        )

    return compact(f"""
        <div class='movie-card'>
            {img}
            <div class='movie-title'>{title}</div>
            {rating_badge(details)}{year_html}
            {match_html}
        </div>
    """)


with st.sidebar:
    st.markdown("## ⚙️ Settings")

    recommendation_count = st.slider(
        "Kitni recommendations chahiye?",
        min_value=3,
        max_value=10,
        value=5,
    )

    show_match = st.toggle("Match % dikhao", value=True)

    st.divider()
    st.markdown("### 📊 Dataset")
    st.metric("Total Movies", f"{len(movies):,}")

    st.divider()
    st.markdown("### ℹ️ About")
    st.caption(
        "Yeh content-based Movie Recommender System hai. "
        "Movies ke tags ke beech cosine similarity nikaal kar "
        "milti-julti movies suggest karta hai. "
        "Posters aur details TMDB API se aate hain."
    )



st.markdown(
    "<div class='hero'><h1>🎬 Movie Recommender System</h1>"
    "<p>Discover your next favorite movie!</p></div>",
    unsafe_allow_html=True
)

st.divider()


if "title" not in movies.columns:
    st.error(
        "movie_list.pkl mein 'title' column nahi hai. "
        "Notebook mein movies dataframe aur pickle export code check karo."
    )
    st.stop()

search_col, select_col = st.columns([1, 2])

with search_col:
    search_query = st.text_input(
        "🔍 Search for a movie",
        placeholder="Enter movie name..."
    )

if search_query.strip():
    filtered_movies = movies[
        movies["title"].astype(str).str.contains(
            search_query.strip(),
            case=False,
            na=False,
            regex=False
        )
    ]
else:
    filtered_movies = movies

movie_options = filtered_movies["title"].dropna().astype(str).tolist()
movie_options = list(dict.fromkeys(movie_options))

if not movie_options:
    st.warning("Koi movie nahi mili. Dusra naam search karo.")
    st.stop()

with select_col:
    selected_movie = st.selectbox(
        f"🎞️ Select a movie ({len(movie_options):,} matches)",
        movie_options
    )

if st.button("🎥 Get Recommendations"):
    st.session_state["result_movie"] = selected_movie


result_movie = st.session_state.get("result_movie")

if result_movie:
    selected_rows = movies[movies["title"].astype(str) == result_movie]

    if selected_rows.empty:
        st.error("Selected movie nahi mili.")
        st.stop()

    selected_movie_id = selected_rows.iloc[0].get("movie_id")

    if selected_movie_id is None:
        st.error("Dataset mein movie_id column missing hai.")
        st.stop()

    with st.spinner("Finding the perfect movies for you..."):
        selected_details = fetch_movie_details(selected_movie_id)
        recommendations = recommend(result_movie, recommendation_count)

        st.markdown(
            "<div class='section-title'>🎬 Selected Movie</div>",
            unsafe_allow_html=True
        )
        st.markdown(
            selected_movie_html(result_movie, selected_details),
            unsafe_allow_html=True
        )

        st.markdown(
            "<div class='section-title'>🍿 Recommended Movies</div>",
            unsafe_allow_html=True
        )

        if recommendations:
            per_row = 5

            for start in range(0, len(recommendations), per_row):
                row_movies = recommendations[start:start + per_row]
                columns = st.columns(per_row)

                for column, movie in zip(columns, row_movies):
                    with column:
                        details = fetch_movie_details(movie["movie_id"])

                        st.markdown(
                            movie_card_html(movie, details, show_match),
                            unsafe_allow_html=True
                        )

                        if details:
                            with st.expander("More Info"):
                                genres = ", ".join(
                                    g.get("name", "") for g in details.get("genres", [])
                                )
                                st.write(
                                    "**Release Date:**",
                                    details.get("release_date") or "N/A"
                                )
                                if genres:
                                    st.write("**Genres:**", genres)
                                st.write(
                                    details.get("overview") or "No overview available."
                                )
                        else:
                            st.caption("Details unavailable")

                st.write("")  

        else:
            st.warning(
                "Recommendations generate nahi hui. "
                "Dataset aur similarity matrix check karo."
            )

else:
    st.info("👆 Upar se koi movie select karo aur **Get Recommendations** dabao.")


st.markdown(
    "<div class='footer'>Made with ❤️ using Streamlit &amp; TMDB API</div>",
    unsafe_allow_html=True
)
