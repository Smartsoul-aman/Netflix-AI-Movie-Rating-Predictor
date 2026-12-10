import base64
import html
import json
import os
import math
import re
import ssl
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="CinePredict | Movie Audience Rating AI", page_icon="🎬", layout="wide", initial_sidebar_state="collapsed")

APP_DIR = Path(__file__).parent
TMDB_API_KEY = ""  # optional: paste your free TMDB key here (themoviedb.org) for the best poster coverage
CSV_PATH = APP_DIR / "netflix_titles.csv"
GROUPS = {
    "Family": ["G", "TV-G", "TV-Y", "TV-Y7", "TV-Y7-FV", "PG", "TV-PG"],
    "Teen": ["PG-13", "TV-14"],
    "Mature": ["R", "TV-MA", "NC-17"],
}
GROUP_INFO = {
    "Family": ("G / PG / TV-PG", "Suitable for kids and the whole family."),
    "Teen": ("PG-13 / TV-14", "Suitable for teenagers; some intense themes."),
    "Mature": ("R / TV-MA", "Intended for adult audiences."),
}
RATING_TO_GROUP = {r: g for g, rs in GROUPS.items() for r in rs}


# ---------------------------------------------------------------
# Background: your own image (netflix_bg.jpg/.png/.webp) or generated poster wall
# Logo: your own file (logo.png / netflix_logo.png) or a text wordmark
# ---------------------------------------------------------------
def find_file(names):
    for n in names:
        if (APP_DIR / n).exists():
            return APP_DIR / n
    return None


def b64(path):
    mime = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "webp": "webp", "svg": "svg+xml"}[path.suffix[1:].lower()]
    return f"data:image/{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def poster_wall():
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900" preserveAspectRatio="xMidYMid slice">',
         '<defs><radialGradient id="g" cx="50%" cy="0%" r="70%"><stop offset="0" stop-color="#E50914" stop-opacity=".45"/>'
         '<stop offset="1" stop-color="#E50914" stop-opacity="0"/></radialGradient></defs><rect width="1600" height="900" fill="#141414"/>']
    for r in range(5):
        for c in range(11):
            x, y = c * 150 - 40 + (r % 2) * 55, r * 215 - 30
            a = 0.05 + 0.10 * abs(math.sin(r * 2.3 + c * 1.7))
            col = "#E50914" if (r + c) % 4 == 0 else "#FFFFFF"
            p.append(f'<rect x="{x}" y="{y}" width="128" height="190" rx="10" fill="{col}" fill-opacity="{a / (2.2 if col == "#E50914" else 3.5):.3f}"/>')
    p.append('<rect width="1600" height="900" fill="url(#g)"/></svg>')
    return "data:image/svg+xml;base64," + base64.b64encode("".join(p).encode()).decode()


bg_file = find_file(["netflix_bg.jpg", "netflix_bg.jpeg", "netflix_bg.png", "netflix_bg.webp"])
bg_css = (f"linear-gradient(rgba(20,20,20,.72), #141414 85%), url({b64(bg_file)})" if bg_file
          else f"linear-gradient(rgba(20,20,20,.15), #141414 92%), url({poster_wall()})")
logo_file = find_file(["netflix_logo.png", "logo.png", "netflix_logo.svg", "logo.svg"])
logo_html = (f'<img src="{b64(logo_file)}" style="height:30px">' if logo_file else '<span class="wordmark">CINEPREDICT</span>')

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@400;500;600;700;800&display=swap');
:root {--red:#E50914; --red-hi:#F6121D; --bg:#141414; --panel:#1F1F1F; --card:#2A2A2A; --text:#FFFFFF; --muted:#A3A3A3;}
html, body, [class*="css"], .stApp {font-family:'Inter',-apple-system,'Segoe UI',sans-serif; color:var(--text);}
.stApp {background-color:var(--bg);}
.stApp::before {content:''; position:fixed; inset:0; z-index:0; pointer-events:none; background-image:__BG__; background-size:cover; background-position:center top; background-repeat:no-repeat;}
[data-testid="stAppViewContainer"], [data-testid="stSidebar"] {position:relative; z-index:1;}
footer, #MainMenu {visibility:hidden;}
header[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1180px; padding-top:1rem; padding-bottom:4rem;}

.nav {display:flex; align-items:center; justify-content:space-between; padding:10px 0 18px 0;}
.wordmark {font-family:'Bebas Neue',Impact,sans-serif; font-size:2.1rem; letter-spacing:3px; color:var(--red); text-shadow:0 2px 12px rgba(229,9,20,.45);}
.navlinks {display:flex; gap:22px; align-items:center; color:#E5E5E5; font-size:.9rem; font-weight:600;}
.navlinks .on {color:#fff;} .avatar {width:32px; height:32px; border-radius:6px; background:linear-gradient(135deg,#E50914,#7A0509);}

.hero {padding:46px 0 26px 0; max-width:720px;}
.badge {display:inline-block; border-left:4px solid var(--red); padding-left:10px; font-weight:800; letter-spacing:2px; font-size:.78rem; color:#E5E5E5; text-transform:uppercase;}
.hero h1 {font-family:'Bebas Neue',Impact,sans-serif !important; font-weight:400 !important; font-size:5rem !important; line-height:.95; letter-spacing:1px; margin:10px 0 10px 0 !important; padding:0 !important; color:#fff !important; text-shadow:0 4px 24px rgba(0,0,0,.7);}
.hero h1 b {color:var(--red);} .hero p {color:#D2D2D2; font-size:1.1rem; max-width:560px;}

.stats {display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:6px 0 26px 0;}
.stat {background:rgba(31,31,31,.85); backdrop-filter:blur(6px); border:1px solid #2F2F2F; border-radius:8px; padding:14px 18px;}
.stat .n {font-family:'Bebas Neue',sans-serif; font-size:2.1rem; letter-spacing:1px; color:#fff; line-height:1;} .stat .l {color:var(--muted); font-size:.74rem; text-transform:uppercase; letter-spacing:1.2px; font-weight:700;}

.sec {font-size:1.35rem; font-weight:800; margin:22px 0 10px 0;} .sec small {color:var(--muted); font-weight:500; font-size:.85rem; margin-left:8px;}
label, [data-testid="stWidgetLabel"] p {color:#E5E5E5 !important; font-weight:600 !important; font-size:.86rem !important;}
[data-baseweb="select"] > div, [data-baseweb="input"] > div {background:#333 !important; border:1px solid #4A4A4A !important; border-radius:6px !important; color:#fff !important;}
[data-baseweb="select"] * {color:#fff !important;}
[data-baseweb="tag"] {background:var(--red) !important; border-radius:4px !important;} [data-baseweb="tag"] * {color:#fff !important;}
[data-baseweb="popover"] ul, [data-baseweb="menu"] {background:#2A2A2A !important;} [data-baseweb="popover"] li:hover {background:#3A3A3A !important;}
[data-baseweb="popover"] li, [data-baseweb="popover"] li *, [role="listbox"] *, [role="option"], [role="option"] * {color:#FFFFFF !important; opacity:1 !important;}
[role="option"][aria-selected="true"], [data-baseweb="popover"] li[aria-selected="true"] {background:#3A3A3A !important;}
[data-testid="stSlider"] [role="slider"] {background:var(--red) !important; border:2px solid #fff !important;} [data-testid="stSliderThumbValue"] {color:#fff !important;}

.stButton > button {background:var(--red); color:#fff; border:none; border-radius:4px; padding:.85rem 2.6rem; font-weight:800; font-size:1.05rem; letter-spacing:.5px; box-shadow:0 8px 24px rgba(229,9,20,.35); transition:all .15s ease;}
.stButton > button:hover {background:var(--red-hi); color:#fff; transform:scale(1.03);} .stButton > button:focus {color:#fff; box-shadow:0 0 0 3px rgba(229,9,20,.4);}

.result {display:flex; gap:34px; align-items:center; background:linear-gradient(100deg, rgba(122,5,9,.55) 0%, rgba(31,31,31,.92) 65%); border:1px solid #3A1A1C; border-radius:10px; padding:30px 34px; margin-top:14px; box-shadow:0 18px 44px rgba(0,0,0,.55);}
.ratingbox {flex:none; text-align:center; border:2px solid #fff; border-radius:8px; padding:14px 26px; min-width:190px;}
.ratingbox .g {font-family:'Bebas Neue',sans-serif; font-size:3.4rem; letter-spacing:2px; line-height:1;} .ratingbox .t {color:#D2D2D2; font-size:.8rem; font-weight:700; letter-spacing:1px;}
.r-title {font-size:.74rem; font-weight:800; letter-spacing:1.8px; color:#FF6B73; text-transform:uppercase;} .r-desc {color:#D2D2D2; margin:4px 0 14px 0;}
.prow {display:flex; align-items:center; gap:12px; margin:7px 0; font-size:.88rem; font-weight:600;} .prow .nm {width:70px; color:#E5E5E5;} .prow .v {width:48px; text-align:right;}
.pbar {flex:1; height:8px; border-radius:6px; background:#3A3A3A; overflow:hidden;} .pbar i {display:block; height:100%; background:#6B6B6B; border-radius:6px;} .pbar i.top {background:var(--red);}

.row {display:grid; grid-template-columns:repeat(6,1fr); gap:12px;}
.mcard {position:relative; aspect-ratio:2/3; border-radius:6px; padding:12px; display:flex; flex-direction:column; justify-content:flex-end; overflow:hidden; transition:transform .2s ease, box-shadow .2s ease;}
.mcard:hover {transform:scale(1.07); z-index:3; box-shadow:0 14px 30px rgba(0,0,0,.7);}
a.mcard, a.mcard:hover, a.mcard:visited {color:#fff !important; text-decoration:none !important; cursor:pointer;}
.mcard .mono {position:absolute; z-index:1; left:0; right:0; top:30%; text-align:center; font-family:'Bebas Neue',sans-serif; font-size:3.8rem; letter-spacing:2px; color:rgba(255,255,255,.2);}
.mcard .go {position:absolute; z-index:2; top:8px; right:8px; background:var(--red); color:#fff; font-size:.66rem; font-weight:800; padding:3px 8px; border-radius:3px; opacity:0; transition:opacity .2s ease;}
.mcard:hover .go {opacity:1;}
.pills {display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-top:14px; color:var(--muted); font-size:.85rem;}
.pills a {background:rgba(255,255,255,.1); color:#fff !important; text-decoration:none !important; padding:6px 14px; border-radius:999px; font-weight:600; font-size:.82rem; transition:background .15s ease;}
.pills a:hover {background:var(--red);}
.mcard img.poster {position:absolute !important; z-index:0 !important; inset:0; width:100%; height:100%; object-fit:cover; border-radius:6px;}
.mcard::after {content:''; position:absolute; inset:0; background:linear-gradient(180deg, transparent 35%, rgba(0,0,0,.85)); }
.mcard > * {position:relative; z-index:1;} .mcard .nn {position:absolute; z-index:1; top:8px; left:10px; font-family:'Bebas Neue',sans-serif; font-size:1.7rem; color:rgba(255,255,255,.85);}
.mcard .tt {font-weight:800; font-size:.86rem; line-height:1.2;} .mcard .mm {color:#CFCFCF; font-size:.7rem; margin-top:3px;}
.note {color:#6E6E6E; font-size:.78rem; text-align:center; margin-top:38px;}
@media (max-width:820px) {.row {grid-template-columns:repeat(2,1fr);} .stats {grid-template-columns:repeat(2,1fr);} .hero h1 {font-size:3.2rem !important;} .result {flex-direction:column;} .navlinks span {display:none;}}
</style>
""".replace("__BG__", bg_css),
    unsafe_allow_html=True,
)



# ---------------------------------------------------------------
# Movie posters (looked up on Wikipedia, needs internet; cards fall back to a gradient)
# ---------------------------------------------------------------
def _norm(t):
    return re.sub(r"[^a-z0-9]", "", t.lower())


def _ssl_contexts(insecure=False):
    """Certificate sources to try, safest first: certifi bundle, OS trust store, Python default."""
    ctxs = []
    try:
        import certifi
        ctxs.append(ssl.create_default_context(cafile=certifi.where()))
    except Exception:
        pass
    try:
        import truststore  # pip install truststore -> uses the Windows/macOS certificate store
        ctxs.append(truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT))
    except Exception:
        pass
    ctxs.append(ssl.create_default_context())
    if insecure:  # opt-in only, never used for requests that carry an API key
        loose = ssl.create_default_context()
        loose.check_hostname, loose.verify_mode = False, ssl.CERT_NONE
        ctxs.append(loose)
    return ctxs


def _get_json(url, headers=None, insecure=False):
    hdrs = {"User-Agent": "Mozilla/5.0 (compatible; CinePredict/1.0)", **(headers or {})}
    last = None
    for ctx in _ssl_contexts(insecure):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdrs), timeout=8, context=ctx) as r:
                return json.load(r)
        except urllib.error.URLError as e:
            if isinstance(e.reason, ssl.SSLError) or "CERTIFICATE" in str(e).upper():
                last = e          # certificate problem: try the next certificate source
                continue
            raise
    raise last


def _poster_imdb(title, year, insecure=False):
    """IMDb's public search-suggestion feed: no key needed, returns the IMDb poster for most movies."""
    q = re.sub(r"\(.*?\)", "", title).strip().lower()
    first = re.sub(r"[^a-z0-9]", "", q[:1]) or "a"
    data = _get_json(f"https://v2.sg.media-imdb.com/suggestion/{first}/{urllib.parse.quote(q, safe='')}.json", insecure=insecure)
    best = None
    for d in data.get("d", []):
        img = (d.get("i") or {}).get("imageUrl")
        if not img or d.get("qid", "movie") not in ("movie", "tvMovie", "video", "tvSpecial"):
            continue
        if _norm(d.get("l", "")) != _norm(title):
            continue
        img = re.sub(r"\._V1_.*\.jpg$", "._V1_UX342_.jpg", img)
        if abs((d.get("y") or 0) - year) <= 1:
            return img
        best = best or img
    return best


def _poster_itunes(title, year, insecure=False):
    q = urllib.parse.urlencode({"term": re.sub(r"\(.*?\)", "", title).strip(), "media": "movie", "entity": "movie", "limit": 15, "country": "US"})
    best = None
    for r in _get_json("https://itunes.apple.com/search?" + q, insecure=insecure).get("results", []):
        name, art = r.get("trackName", ""), r.get("artworkUrl100")
        if not art or _norm(title) not in _norm(name) and _norm(name) not in _norm(title):
            continue
        try:
            gap = abs(int(r.get("releaseDate", "0000")[:4]) - year)
        except ValueError:
            gap = 99
        if _norm(name) == _norm(title) and gap <= 1 or gap == 0:
            return art.replace("100x100bb", "400x600bb")
        if best is None and _norm(name) == _norm(title):
            best = art.replace("100x100bb", "400x600bb")
    return best


def _poster_wikipedia(title, year, insecure=False):
    q = urllib.parse.urlencode({
        "action": "query", "format": "json", "generator": "search", "gsrsearch": f"{title} {year} film",
        "gsrnamespace": 0, "gsrlimit": 6, "prop": "pageimages", "piprop": "thumbnail", "pithumbsize": 420,
    })
    pages = list(_get_json("https://en.wikipedia.org/w/api.php?" + q, insecure=insecure).get("query", {}).get("pages", {}).values())
    pages.sort(key=lambda p: (0 if "film" in p["title"].lower() else 1, p.get("index", 99)))
    for p in pages:
        if "thumbnail" in p and _norm(title) in _norm(p["title"]):
            return p["thumbnail"]["source"]
    return None


def _tmdb_key():
    k = (st.session_state.get("tmdb_key") or "").strip() or TMDB_API_KEY or os.environ.get("TMDB_API_KEY", "")
    if not k:
        try:
            k = st.secrets.get("TMDB_API_KEY", "")
        except Exception:
            k = ""
    if not k:
        try:
            from google.colab import userdata
            k = userdata.get("TMDB_API_KEY") or ""
        except Exception:
            k = ""
    return k


def _poster_tmdb(title, year, key):
    headers = {"User-Agent": "Mozilla/5.0 (compatible; CinePredict/1.0)"}
    params = {"query": re.sub(r"\(.*?\)", "", title).strip()}
    if key.startswith("eyJ"):            # v4 read-access token
        headers["Authorization"] = f"Bearer {key}"
    else:                                # v3 API key
        params["api_key"] = key
    for extra in ({"year": year}, {}):
        url = "https://api.themoviedb.org/3/search/movie?" + urllib.parse.urlencode({**params, **extra})
        for res in _get_json(url, headers).get("results", []):
            if res.get("poster_path"):
                return "https://image.tmdb.org/t/p/w342" + res["poster_path"]
    return None


def _poster(title, year, key="", insecure=False):
    """Returns (image_url or None, status text). Tries TMDB (if a key is set), IMDb, iTunes, then Wikipedia."""
    sources = [("IMDb", lambda t, y: _poster_imdb(t, y, insecure)), ("iTunes", lambda t, y: _poster_itunes(t, y, insecure)),
               ("Wikipedia", lambda t, y: _poster_wikipedia(t, y, insecure))]
    if key:
        sources.insert(0, ("TMDB", lambda t, y: _poster_tmdb(t, y, key)))
    notes = []
    for name, fn in sources:
        try:
            url = fn(title, year)
            if url:
                return url, f"found via {name}"
            notes.append(f"{name}: no match")
        except Exception as e:
            notes.append(f"{name}: {type(e).__name__} {str(e)[:70]}")
    return None, "; ".join(notes)


@st.cache_resource
def _poster_store():
    return {}


def fetch_posters(items, key="", insecure=False):
    """Posters found once are remembered; failed lookups are retried next time."""
    store = _poster_store()
    missing = [it for it in items if not (store.get(it) and store[it][0])]
    if missing:
        with st.spinner("Loading movie posters..."):
            with ThreadPoolExecutor(6) as ex:
                for it, res in zip(missing, ex.map(lambda it: _poster(*it, key, insecure), missing)):
                    store[it] = res
    return [store.get(it, (None, "")) for it in items]


# ---------------------------------------------------------------
# Data + model (trained automatically on first run, then cached)
# ---------------------------------------------------------------
@st.cache_resource(show_spinner="Training the model on Netflix movies (first run only)...")
def load_everything():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"netflix_titles.csv not found in {APP_DIR}. Put it next to this app.")
    df = pd.read_csv(CSV_PATH)
    df = df[df["type"] == "Movie"].dropna(subset=["rating", "duration", "listed_in"]).copy()
    df["group"] = df["rating"].map(RATING_TO_GROUP)
    df = df.dropna(subset=["group"])
    df["runtime"] = df["duration"].str.extract(r"(\d+)").astype(float)
    df["genre_list"] = df["listed_in"].str.split(", ")
    df["main_country"] = df["country"].fillna("Other").str.split(",").str[0].str.strip().replace("", "Other")

    gcount = df["genre_list"].explode().value_counts()
    genres = sorted(gcount[gcount >= 30].index)
    top_c = df["main_country"].value_counts().head(15).index.tolist()
    countries = sorted(set(top_c) | {"Other"})
    df["main_country"] = df["main_country"].where(df["main_country"].isin(countries), "Other")

    feat_cols = ["release_year", "runtime"] + [f"g_{g}" for g in genres] + [f"c_{c}" for c in countries]
    X = pd.DataFrame(0.0, index=df.index, columns=feat_cols)
    X["release_year"], X["runtime"] = df["release_year"], df["runtime"]
    for g in genres:
        X[f"g_{g}"] = df["genre_list"].apply(lambda L: g in L).astype(float)
    for c in countries:
        X[f"c_{c}"] = (df["main_country"] == c).astype(float)

    Xtr, Xte, ytr, yte = train_test_split(X, df["group"], test_size=0.2, random_state=42, stratify=df["group"])
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1).fit(Xtr, ytr)
    joblib.dump({"model": model, "columns": feat_cols}, APP_DIR / "netflix_model.pkl")
    return {"model": model, "cols": feat_cols, "genres": genres, "countries": countries, "df": df, "acc": model.score(Xte, yte)}


try:
    D = load_everything()
except Exception as e:
    st.error(f"Could not load or train the model.\n\nDetails: {e}")
    st.stop()
model, df = D["model"], D["df"]

# ---------------------------------------------------------------
# Header
# ---------------------------------------------------------------
st.markdown(
    f'<div class="nav">{logo_html}<div class="navlinks"><span class="on">Home</span><span>Predictor</span><span>Insights</span><div class="avatar"></div></div></div>'
    '<div class="hero"><div class="badge">AI Rating Predictor</div>'
    '<h1>Will your movie be <b>family friendly</b> or <b>mature</b>?</h1>'
    '<p>Describe a movie by genre, country, year and runtime. Our model, trained on thousands of real Netflix movies, predicts its audience rating.</p></div>'
    '<div class="stats">'
    f'<div class="stat"><div class="n">{len(df):,}</div><div class="l">Netflix movies</div></div>'
    f'<div class="stat"><div class="n">{len(D["genres"])}</div><div class="l">Genres</div></div>'
    f'<div class="stat"><div class="n">{len(D["countries"])}</div><div class="l">Countries</div></div>'
    f'<div class="stat"><div class="n">{D["acc"] * 100:.0f}%</div><div class="l">Model accuracy</div></div></div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------
st.markdown('<div class="sec">Build your movie</div>', unsafe_allow_html=True)
c1, c2 = st.columns([3, 2])
with c1:
    sel_genres = st.multiselect("Genres", D["genres"], default=["Dramas"], max_selections=4)
with c2:
    country = st.selectbox("Country of origin", D["countries"], index=D["countries"].index("United States") if "United States" in D["countries"] else 0)
c3, c4 = st.columns(2)
with c3:
    year = st.slider("Release year", 1950, 2025, 2019)
with c4:
    runtime = st.slider("Runtime (minutes)", 40, 240, 105)
st.write("")
go = st.button("▶  Predict Audience Rating")

# ---------------------------------------------------------------
# Predict
# ---------------------------------------------------------------
if go:
    if not sel_genres:
        st.warning("Please choose at least one genre.")
    else:
        row = pd.DataFrame(0.0, index=[0], columns=D["cols"])
        row["release_year"], row["runtime"] = year, runtime
        for g in sel_genres:
            row[f"g_{g}"] = 1.0
        row[f"c_{country}"] = 1.0
        probs = dict(zip(model.classes_, model.predict_proba(row)[0]))
        st.session_state["res"] = {"probs": probs, "genres": sel_genres, "year": year, "runtime": runtime}

res = st.session_state.get("res")
if res:
    probs = res["probs"]
    best = max(probs, key=probs.get)
    bars = "".join(
        f'<div class="prow"><span class="nm">{g}</span><div class="pbar"><i class="{"top" if g == best else ""}" style="width:{probs.get(g, 0) * 100:.0f}%"></i></div><span class="v">{probs.get(g, 0) * 100:.0f}%</span></div>'
        for g in ["Family", "Teen", "Mature"]
    )
    st.markdown('<div class="sec">Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="result"><div class="ratingbox"><div class="g">{best.upper()}</div><div class="t">{GROUP_INFO[best][0]}</div></div>'
        f'<div style="flex:1"><div class="r-title">Predicted audience</div><div class="r-desc">{GROUP_INFO[best][1]} Confidence: {probs[best] * 100:.0f}%.</div>{bars}</div></div>',
        unsafe_allow_html=True,
    )

    # "More like this" row from real Netflix movies
    pool = df[df["group"] == best].copy()
    pool["ov"] = pool["genre_list"].apply(lambda L: len(set(L) & set(res["genres"])))
    pool = pool[pool["ov"] > 0]
    pool["score"] = pool["ov"] * 3 - (pool["runtime"] - res["runtime"]).abs() / 30 - (pool["release_year"] - res["year"]).abs() / 10
    top = pool.sort_values("score", ascending=False).head(6)
    if len(top):
        shades = ["#7A0509", "#3B1C32", "#12355B", "#1F4D3A", "#5B3A12", "#4A1E5C"]
        rows = list(top.itertuples())
        results = fetch_posters(tuple((r.title, int(r.release_year)) for r in rows), _tmdb_key(), bool(st.session_state.get("ssl_insecure")))
        cards = ""
        for i, (r, (img, _)) in enumerate(zip(rows, results)):
            grad = f"linear-gradient(160deg,{shades[i % 6]},#141414)"
            link = "https://www.netflix.com/search?q=" + urllib.parse.quote(r.title)
            pic = f'<img class="poster" src="{img}" alt="" referrerpolicy="no-referrer">' if img else ""
            mono = "" if img else '<span class="mono">' + "".join(w[0] for w in re.findall(r"[A-Za-z0-9]+", r.title)[:2]).upper() + "</span>"
            cards += (f'<a class="mcard" href="{link}" target="_blank" rel="noopener noreferrer" style="background:{grad}">{pic}{mono}'
                      f'<span class="go">▶ Netflix</span><span class="nn">{i + 1}</span>'
                      f'<div class="tt">{html.escape(r.title)}</div>'
                      f'<div class="mm">{r.release_year} · {r.rating} · {int(r.runtime)} min</div></a>')
        st.markdown('<div class="sec">More like this<small>click a movie to find it on Netflix</small></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="row">{cards}</div>', unsafe_allow_html=True)
        pills = "".join(f'<a href="https://www.netflix.com/search?q={urllib.parse.quote(g)}" target="_blank" rel="noopener noreferrer">{html.escape(g)}</a>' for g in res["genres"])
        st.markdown(f'<div class="pills">Browse more on Netflix: {pills}</div>', unsafe_allow_html=True)
        if results and all(not img and "CERTIFICATE" in st_ for img, st_ in results):
            st.info("Poster lookup is blocked by your computer's SSL certificates (often antivirus HTTPS scanning or an old Python install). "
                    "Fix: run `pip install -U certifi truststore` and restart the app, or open **Poster settings** below and switch on the SSL option.")
        with st.expander("Poster settings and lookup status", expanded=not any(img for img, _ in results)):
            st.checkbox("Skip SSL certificate check for poster lookups (only if your network or antivirus blocks it; never used for the TMDB key)", key="ssl_insecure")
            st.text_input("Optional: TMDB API key for reliable posters (free at themoviedb.org)", type="password", key="tmdb_key")
            for r, (img, status) in zip(rows, results):
                st.write(f"{'✅' if img else '⚠️'} {r.title}: {status}")

st.markdown(f'<div class="note">Random Forest model trained on Netflix catalogue data (titles up to 2021). Posters are loaded from Wikipedia. Predictions are a statistical guide, not an official rating.</div>', unsafe_allow_html=True)
