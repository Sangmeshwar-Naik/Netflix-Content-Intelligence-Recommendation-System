from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Netflix Content Intelligence", page_icon="🎬", layout="wide")

DATA_PATH = Path(__file__).parent / "data" / "Dataset.csv"

@st.cache_data
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        raw = pd.read_csv(uploaded_file)
    else:
        raw = pd.read_csv(DATA_PATH)
    raw.columns = [str(c).strip() for c in raw.columns]
    required = ["show_id", "type", "title", "director", "country", "date_added",
                "release_year", "rating", "duration", "listed_in"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))
    for col in raw.columns:
        if raw[col].dtype == "object":
            raw[col] = raw[col].fillna("Unknown").astype(str).str.strip()
    raw["release_year"] = pd.to_numeric(raw["release_year"], errors="coerce")
    raw["date_added_parsed"] = pd.to_datetime(raw["date_added"], errors="coerce")
    raw["duration_value"] = pd.to_numeric(raw["duration"].str.extract(r"(\d+)")[0], errors="coerce")
    raw["duration_unit"] = np.where(raw["duration"].str.contains("Season", case=False), "Seasons",
                              np.where(raw["duration"].str.contains("min", case=False), "Minutes", "Unknown"))
    return raw

def clean_text(s):
    return s.fillna("Unknown").astype(str).replace({"": "Unknown"})

def build_classifier(data, target, features, min_class_count=1):
    frame = data[features + [target]].copy()
    frame = frame.replace({"Unknown": np.nan, "": np.nan})
    frame = frame.dropna(subset=[target])
    if min_class_count > 1:
        counts = frame[target].value_counts()
        frame = frame[frame[target].isin(counts[counts >= min_class_count].index)]
    X, y = frame[features], frame[target]
    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    categorical = [c for c in features if c in X.select_dtypes(include="object").columns]
    numeric = [c for c in features if c not in categorical]
    transformers = []
    if categorical:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical))
    if numeric:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ]), numeric))
    prep = ColumnTransformer(transformers)
    model = Pipeline([
        ("prep", prep),
        ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced"))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return model, X_test, y_test, pred, frame

def show_classifier_results(y_test, pred, title):
    acc = accuracy_score(y_test, pred)
    st.metric("Hold-out test accuracy", f"{acc:.1%}")
    st.caption("Accuracy is measured on a held-out test split. It is not a guarantee of real-world performance.")
    labels = sorted(pd.Series(y_test).unique())
    cm = confusion_matrix(y_test, pred, labels=labels)
    fig = px.imshow(cm, x=labels, y=labels, text_auto=True, aspect="auto",
                    labels=dict(x="Predicted", y="Actual", color="Count"),
                    title=f"{title} — confusion matrix")
    st.plotly_chart(fig, use_container_width=True)
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

def main():
    st.title("🎬 Netflix Content Intelligence & Recommendation System")
    st.markdown("**A complete machine-learning portfolio project** covering recommendations, classification, clustering, forecasting and business insights.")
    with st.sidebar:
        st.header("Dataset")
        uploaded = st.file_uploader("Upload Dataset.csv (optional)", type=["csv"])
        st.caption("The supplied Netflix dataset is loaded automatically when no file is uploaded.")
        st.divider()
        st.markdown("**Project toolkit**")
        st.write("Python · Pandas · Scikit-learn · Plotly · Streamlit")

    try:
        df = load_data(uploaded)
    except Exception as exc:
        st.error(f"Could not load the dataset: {exc}")
        st.stop()

    st.success(f"Dataset loaded: {len(df):,} titles · {df.shape[1]-1} original columns")
    tabs = st.tabs([
        "Overview", "1 · Recommendations", "2 · Type Prediction",
        "3 · Rating Classification", "4 · Content Clusters",
        "5 · Trend Forecast", "6 · Business Insights"
    ])

    with tabs[0]:
        st.subheader("Dataset overview")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total titles", f"{len(df):,}")
        c2.metric("Movies", f"{(df.type == 'Movie').sum():,}")
        c3.metric("TV Shows", f"{(df.type == 'TV Show').sum():,}")
        c4.metric("Release years", f"{df.release_year.nunique():,}")
        left, right = st.columns(2)
        with left:
            st.plotly_chart(px.pie(df, names="type", title="Content type distribution", hole=.45), use_container_width=True)
        with right:
            rating_counts = df["rating"].value_counts().head(12).rename_axis("rating").reset_index(name="titles")
            st.plotly_chart(px.bar(rating_counts, x="rating", y="titles", title="Most common audience ratings"), use_container_width=True)
        year_counts = df["release_year"].value_counts().sort_index().reset_index()
        year_counts.columns = ["release_year", "titles"]
        st.plotly_chart(px.line(year_counts, x="release_year", y="titles", markers=True, title="Titles by original release year"), use_container_width=True)
        st.subheader("Dataset preview")
        st.dataframe(df.drop(columns=["date_added_parsed", "duration_value", "duration_unit"]).head(30), use_container_width=True)
        st.download_button("Download cleaned dataset", df.to_csv(index=False).encode("utf-8"), "netflix_cleaned.csv", "text/csv")

    with tabs[1]:
        st.subheader("Task 1 — Content-based recommendation")
        st.write("Find titles with similar genres, content type, country and director metadata. Similarity is calculated with TF-IDF and cosine similarity.")
        titles = sorted(df["title"].dropna().unique().tolist())
        chosen = st.selectbox("Choose a Netflix title", titles, key="rec_title")
        count = st.slider("Number of recommendations", 3, 15, 8, key="rec_count")
        if st.button("Recommend similar titles", type="primary"):
            content = (df["type"] + " " + df["listed_in"] + " " + df["country"] + " " + df["director"]).str.lower()
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1).fit_transform(content)
            idxs = df.index[df["title"] == chosen].tolist()
            if not idxs:
                st.warning("Title not found.")
            else:
                idx = df.index.get_loc(idxs[0])
                scores = cosine_similarity(matrix[idx], matrix).flatten()
                order = np.argsort(scores)[::-1]
                rows = []
                for j in order:
                    if j == idx or df.iloc[j]["title"] == chosen:
                        continue
                    rows.append({"Title": df.iloc[j]["title"], "Type": df.iloc[j]["type"],
                                 "Release year": int(df.iloc[j]["release_year"]) if pd.notna(df.iloc[j]["release_year"]) else "—",
                                 "Genres": df.iloc[j]["listed_in"], "Similarity": round(float(scores[j]), 3)})
                    if len(rows) >= count:
                        break
                st.dataframe(pd.DataFrame(rows), use_container_width=True)
                st.caption("Similarity is a metadata-based score, not a measure of audience preference or guaranteed relevance.")

    with tabs[2]:
        st.subheader("Task 2 — Movie vs TV Show prediction")
        st.write("A Logistic Regression classifier predicts content type from metadata. The target column `type` is excluded from the input features.")
        features = ["release_year", "director", "country", "rating", "duration", "listed_in"]
        if st.button("Train and evaluate type model", type="primary"):
            with st.spinner("Training model..."):
                model, X_test, y_test, pred, _ = build_classifier(df, "type", features)
            show_classifier_results(y_test, pred, "Content type")
            st.session_state["type_model"] = model
        st.markdown("**Try a prediction**")
        a, b, c = st.columns(3)
        year = a.number_input("Release year", 1900, 2035, 2020, key="type_year")
        director = b.text_input("Director", "Unknown", key="type_director")
        country = c.text_input("Country", "United States", key="type_country")
        d, e, f = st.columns(3)
        rating = d.selectbox("Rating", sorted(df.rating.unique()), key="type_rating")
        duration = e.text_input("Duration", "100 min", key="type_duration")
        genre = f.text_input("Genres", "Dramas, Comedies", key="type_genre")
        if st.button("Predict content type"):
            if "type_model" not in st.session_state:
                model, *_ = build_classifier(df, "type", features)
                st.session_state["type_model"] = model
            sample = pd.DataFrame([{"release_year": year, "director": director, "country": country,
                                    "rating": rating, "duration": duration, "listed_in": genre}])
            st.info("Predicted type: **" + st.session_state["type_model"].predict(sample)[0] + "**")

    with tabs[3]:
        st.subheader("Task 3 — Audience rating classification")
        st.write("Predicts the Netflix maturity/audience rating label from available content metadata. Very rare labels are excluded from training so the train/test split can be evaluated reliably.")
        rating_features = ["type", "release_year", "director", "country", "duration", "listed_in"]
        if st.button("Train and evaluate rating model", type="primary"):
            with st.spinner("Training rating classifier..."):
                model, X_test, y_test, pred, used = build_classifier(df, "rating", rating_features, min_class_count=10)
            st.caption(f"Training/evaluation records: {len(used):,}. Rating labels with fewer than 10 records were omitted from this model.")
            show_classifier_results(y_test, pred, "Audience rating")
            st.session_state["rating_model"] = model
        st.info("Interpretation: the `rating` field is a content classification label (for example TV-MA or PG-13), not a user review score.")

    with tabs[4]:
        st.subheader("Task 4 — Unsupervised content segmentation")
        st.write("K-Means groups titles using content type, genres, country and release year. Cluster labels are algorithmic groups, not official Netflix categories.")
        k = st.slider("Number of clusters (K)", 2, 10, 5)
        if st.button("Run K-Means clustering", type="primary"):
            text_features = (df["type"] + " " + df["listed_in"] + " " + df["country"]).str.lower()
            tfidf = TfidfVectorizer(stop_words="english", max_features=2500).fit_transform(text_features)
            svd = TruncatedSVD(n_components=2, random_state=42)
            coords = svd.fit_transform(tfidf)
            labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(tfidf)
            cluster_df = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], "cluster": labels.astype(str),
                                       "title": df["title"], "type": df["type"], "genres": df["listed_in"],
                                       "release_year": df["release_year"]})
            st.plotly_chart(px.scatter(cluster_df, x="x", y="y", color="cluster", hover_name="title",
                                       hover_data=["type", "genres", "release_year"],
                                       title="K-Means clusters (2D SVD projection)", opacity=.7), use_container_width=True)
            summary = cluster_df.groupby("cluster").agg(Titles=("title", "count"),
                    Dominant_type=("type", lambda x: x.mode().iat[0]),
                    Median_release_year=("release_year", "median")).reset_index()
            st.dataframe(summary, use_container_width=True)
            st.session_state["clusters"] = cluster_df
            st.download_button("Download cluster assignments", cluster_df.to_csv(index=False).encode("utf-8"),
                               "netflix_cluster_assignments.csv", "text/csv")

    with tabs[5]:
        st.subheader("Task 5 — Content release trend forecasting")
        st.write("Forecasts the number of titles added to this dataset per calendar year using the `date_added` field and a linear trend model.")
        yearly = df.dropna(subset=["date_added_parsed"]).assign(add_year=lambda x: x.date_added_parsed.dt.year).groupby("add_year").size().reset_index(name="titles_added")
        yearly = yearly[yearly["add_year"] >= 2008]
        if len(yearly) >= 3:
            horizon = st.slider("Forecast horizon (years)", 1, 5, 3)
            if st.button("Generate forecast", type="primary"):
                X = yearly[["add_year"]].values
                y = yearly["titles_added"].values
                model = LinearRegression().fit(X, y)
                future_years = np.arange(int(yearly.add_year.max()) + 1, int(yearly.add_year.max()) + horizon + 1)
                forecast = np.maximum(0, model.predict(future_years.reshape(-1, 1))).round().astype(int)
                future = pd.DataFrame({"add_year": future_years, "titles_added": forecast, "series": "Forecast"})
                history = yearly.assign(series="Historical")
                plot_data = pd.concat([history, future], ignore_index=True)
                fig = px.line(plot_data, x="add_year", y="titles_added", color="series", markers=True,
                              title="Historical additions and linear trend forecast")
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(future, use_container_width=True)
                st.caption("Important limitation: this forecasts additions represented in the supplied dataset, not Netflix's actual future releases. The dataset is a snapshot and the forecast is a simple baseline.")
                st.metric("Historical trend model R²", f"{model.score(X, y):.3f}")
        else:
            st.warning("Not enough valid date_added years to fit a trend model.")

    with tabs[6]:
        st.subheader("Task 6 — End-to-end content analytics and business insights")
        st.write("Automated descriptive insights from the supplied catalogue. These are observations about this dataset, not claims about Netflix's internal business performance.")
        total = len(df)
        movie_pct = (df.type == "Movie").mean() * 100
        top_genres = df["listed_in"].str.split(", ").explode().value_counts().head(8)
        top_countries = df["country"].str.split(", ").explode().replace("Unknown", np.nan).dropna().value_counts().head(8)
        top_year = int(df["release_year"].mode().iat[0])
        st.markdown(f"- The dataset contains **{total:,} titles**.")
        st.markdown(f"- **{movie_pct:.1f}%** of records are Movies; the remainder are TV Shows.")
        st.markdown(f"- The most frequent release year is **{top_year}**.")
        st.markdown(f"- The most common listed genre is **{top_genres.index[0]}** ({int(top_genres.iloc[0]):,} genre occurrences).")
        st.markdown(f"- The most frequently represented country is **{top_countries.index[0]}** ({int(top_countries.iloc[0]):,} country occurrences).")
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(px.bar(top_genres.sort_values().reset_index(name="count"), x="count", y="listed_in",
                                   orientation="h", title="Most common genres"), use_container_width=True)
        with c2:
            st.plotly_chart(px.bar(top_countries.sort_values().reset_index(name="count"), x="count", y="country",
                                   orientation="h", title="Most represented countries"), use_container_width=True)
        st.markdown("**Data-quality checks**")
        quality = pd.DataFrame({"Column": df.columns, "Missing values": [int(df[c].isna().sum()) for c in df.columns],
                                "Unique values": [int(df[c].nunique()) for c in df.columns]})
        st.dataframe(quality, use_container_width=True)
        st.markdown("**Suggested next steps**")
        st.write("Collect viewing hours, completion rates, user ratings and subscription outcomes before making claims about title popularity, engagement or commercial success.")

    st.divider()
    st.caption("Built for the Auspify Technologies Machine Learning Internship task list · Educational project · Dataset: user-provided Dataset.csv")

if __name__ == "__main__":
    main()
