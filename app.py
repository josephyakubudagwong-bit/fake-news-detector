import html
import re
import urllib.request
import xml.etree.ElementTree as ET
from urllib.parse import quote_plus

import joblib
import nltk
import pandas as pd
import streamlit as st

# Download NLTK word lists only if missing (needed when online hosting)
for path, name in [("corpora/stopwords", "stopwords"),
                   ("tokenizers/punkt_tab", "punkt_tab"),
                   ("corpora/wordnet.zip", "wordnet")]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(name)

from preprocess import clean_text

FEEDS = {
    "Premium Times (Nigeria)": "https://www.premiumtimesng.com/feed",
    "Channels TV (Nigeria)": "https://www.channelstv.com/feed/",
    "Punch (Nigeria)": "https://punchng.com/feed/",
    "Vanguard (Nigeria)": "https://www.vanguardngr.com/feed/",
    "Daily Trust (Nigeria)": "https://dailytrust.com/feed/",
    "BBC World": "https://feeds.bbci.co.uk/news/world/rss.xml",
    "Al Jazeera (World)": "https://www.aljazeera.com/xml/rss/all.xml",
}

# Words showing that a story is about Nigeria
NIGERIA_WORDS = (r"\b(nigeria|nigerian|naira|abuja|lagos|jos|plateau state|"
                 r"kano|kaduna|tinubu|inec|efcc)\b")

st.set_page_config(page_title="Fake News Detector", page_icon="📰")

# ---------- Page design ----------
st.markdown("""
<style>
.block-container {max-width: 760px; padding-top: 3.5rem;}
.masthead {background: #102A43; color: #FFFFFF; padding: 26px 24px;
           border-bottom: 6px solid #F0B429; margin-bottom: 18px;}
.masthead h1 {font-family: Georgia, serif; font-size: 2rem;
              color: #FFFFFF; margin: 0; padding: 0;}
.masthead p {margin: 8px 0 0; color: #D9E2EC;}
.verdict {border: 4px double; padding: 18px; text-align: center;
          margin: 18px 0 10px; font-family: Georgia, serif;}
.verdict b {display: block; font-size: 2.1rem;}
.real {color: #12633A; background: #E3F9E5;}
.fake {color: #9B1C1C; background: #FFEAEA;}
.unsure {color: #7A4F01; background: #FFF3C4;}
div.stButton > button {width: 100%; font-weight: 600;}
</style>
<div class="masthead">
  <h1>Fake News Detection System</h1>
  <p>Check the writing pattern of a news story with NLP and
  Machine Learning.</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return (joblib.load("models/vectorizer.joblib"),
            joblib.load("models/model.joblib"))


def strip_tags(text):
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


@st.cache_data(ttl=600)
def get_news(url):
    """Read the latest stories from a news website's RSS feed."""
    request = urllib.request.Request(url,
                                     headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        root = ET.fromstring(response.read())
    full = "{http://purl.org/rss/1.0/modules/content/}encoded"
    stories = {}
    for item in root.iter("item"):
        title = strip_tags(item.findtext("title"))
        body = strip_tags(item.findtext(full) or item.findtext("description"))
        stories[title] = title + ". " + body
        if len(stories) == 10:
            break
    return stories


def use_story(story):
    st.session_state["news"] = story


def find_doubts(text, cleaned, features, confidence):
    """Return the reasons the result cannot be trusted (empty if none)."""
    reasons = []
    if len(cleaned.split()) < 50:
        reasons.append("The text is too short. Paste the full article.")
    if features.nnz < 20:
        reasons.append("The model recognises very few of the words or "
                       "phrases.")
    if confidence < 0.75:
        reasons.append(f"The model is not sure enough (confidence "
                       f"{confidence:.1%}, below 75%).")
    if re.search(NIGERIA_WORDS, text, re.IGNORECASE):
        reasons.append("The story is about Nigeria, but the model learned "
                       "mostly from US and Western news.")
    return reasons


def show_related(text):
    query = " ".join(text.strip().split("\n")[0].split()[:12])
    st.subheader("Compare with other sources")
    left, right = st.columns(2)
    left.link_button("Related news stories",
                     "https://news.google.com/search?q=" + quote_plus(query),
                     width="stretch")
    right.link_button("Search fact-checks",
                      "https://www.google.com/search?q="
                      + quote_plus(query + " fact check"),
                      width="stretch")


vectorizer, model = load_model()
detect, about = st.tabs(["Detect news", "About"])

with detect:
    with st.expander("Load today's news (needs internet)"):
        source = st.selectbox("News source", list(FEEDS))
        if st.toggle("Show latest stories"):
            try:
                stories = get_news(FEEDS[source])
                headline = st.selectbox("Story", list(stories))
                st.button("Use this story", on_click=use_story,
                          args=(stories[headline],))
            except Exception:
                st.error("Could not load this source. Check your internet "
                         "or choose another source.")

    text = st.text_area("News headline or article", height=230, key="news",
                        placeholder="Paste an English news story here")

    if st.button("Detect news", type="primary"):
        cleaned = clean_text(text)
        features = vectorizer.transform([cleaned])

        if features.nnz == 0:
            st.warning("Please enter a longer English news text.")
        else:
            prob = model.predict_proba(features)[0]   # [fake, real]
            real = prob[1] > prob[0]
            confidence = float(max(prob))
            reasons = find_doubts(text, cleaned, features, confidence)
            if reasons:
                style, label = "unsure", "UNCERTAIN"
                note = "Please verify with trusted sources"
            else:
                style, label = (("real", "LIKELY REAL") if real
                                else ("fake", "LIKELY FAKE"))
                note = f"Model confidence: {confidence:.1%}"
            st.markdown(
                f'<div class="verdict {style}"><b>{label}</b>{note}</div>',
                unsafe_allow_html=True)
            if reasons:
                st.write("**Why it is uncertain:**")
                for reason in reasons:
                    st.write("- " + reason)
            else:
                st.progress(confidence)
            st.caption("This result is based on writing patterns. The facts "
                       "have not been checked.")
            show_related(text)

with about:
    st.write("The text is cleaned with NLTK, converted to numbers with "
             "TF-IDF, and classified by a Support Vector Machine (SVM).")
    st.subheader("Model performance on test data")
    st.dataframe(pd.read_csv("models/results.csv").round(4),
                 hide_index=True)
    st.subheader("Technologies used")
    st.write("Python, Streamlit, Pandas, NLTK, Scikit-learn, Joblib")
    st.subheader("Dataset")
    st.write("ISOT Fake News Dataset, University of Victoria.")
    st.subheader("Limitations")
    st.write("Trained on English, mostly Western news from 2015 to 2018. "
             "It judges writing patterns and does not check facts.")
