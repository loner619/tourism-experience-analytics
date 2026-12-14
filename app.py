import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Tourism Experience Analytics", layout="wide")
st.title("🌍 Tourism Experience Analytics & Recommendation System")

@st.cache_data
def load_data():
    return pd.read_csv("tourism_cleaned.csv")

@st.cache_resource
def build_models(df):
    ml_df = df[['ContinentId', 'RegionId', 'CountryId', 'VisitYear', 'VisitMonth', 'AttractionId', 'AttractionTypeId', 'VisitMode', 'Rating']].dropna().copy()
    
    X_reg = ml_df[['ContinentId', 'RegionId', 'CountryId', 'VisitYear', 'VisitMonth', 'AttractionId', 'AttractionTypeId', 'VisitMode']]
    reg_model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42).fit(X_reg, ml_df['Rating'])
    
    X_clf = ml_df[['ContinentId', 'RegionId', 'CountryId', 'VisitYear', 'VisitMonth', 'AttractionId', 'AttractionTypeId', 'Rating']]
    clf_model = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42).fit(X_clf, ml_df['VisitMode'])
    
    user_item = df.pivot_table(index='UserId', columns='Attraction', values='Rating').fillna(0)
    item_sim_df = pd.DataFrame(cosine_similarity(user_item.T), index=user_item.columns, columns=user_item.columns)
    
    return reg_model, clf_model, item_sim_df

df = load_data()
reg_model, clf_model, item_sim_df = build_models(df)

tab1, tab2, tab3 = st.tabs(["📊 EDA Overview", "🎯 Attraction Recommender", "🤖 ML Predictions"])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Visits", f"{len(df):,}")
    c2.metric("Average Rating", f"{df['Rating'].mean():.2f} / 5.0")
    c3.metric("Unique Users", f"{df['UserId'].nunique():,}")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Top 10 Most Visited Attractions")
        st.bar_chart(df["Attraction"].value_counts().head(10))
    with col_b:
        st.subheader("Visits by Visit Mode")
        st.bar_chart(df["VisitModeName"].value_counts())

with tab2:
    st.subheader("Find Similar Attractions")
    selected_attr = st.selectbox("Select an Attraction you enjoyed:", sorted(item_sim_df.columns))
    top_n = st.slider("Number of recommendations:", 3, 10, 5)
    if st.button("Get Recommendations"):
        recs = item_sim_df[selected_attr].sort_values(ascending=False)[1:top_n+1]
        rec_table = pd.DataFrame({"Recommended Attraction": recs.index, "Similarity Score": recs.values.round(3)})
        st.table(rec_table)

with tab3:
    st.subheader("Predict Visitor Rating & Travel Segment")
    attr_lookup = df[["Attraction", "AttractionId", "AttractionTypeId"]].drop_duplicates().set_index("Attraction")
    country_lookup = df[["UserCountry", "CountryId", "RegionId", "ContinentId"]].dropna().drop_duplicates(subset=["UserCountry"]).set_index("UserCountry")
    mode_map = {1: "Business", 2: "Couples", 3: "Family", 4: "Friends", 5: "Solo"}

    col1, col2 = st.columns(2)
    with col1:
        chosen_country = st.selectbox("Tourist Home Country:", sorted(country_lookup.index))
        chosen_attr = st.selectbox("Target Attraction:", sorted(attr_lookup.index))
    with col2:
        visit_month = st.slider("Visit Month:", 1, 12, 7)
        visit_year = st.selectbox("Visit Year:", sorted(df["VisitYear"].unique(), reverse=True))

    if st.button("Run Predictions"):
        c_info = country_lookup.loc[chosen_country]
        a_info = attr_lookup.loc[chosen_attr]
        
        X_clf_in = [[c_info["ContinentId"], c_info["RegionId"], c_info["CountryId"], visit_year, visit_month, a_info["AttractionId"], a_info["AttractionTypeId"], 4]]
        pred_mode_id = int(clf_model.predict(X_clf_in)[0])
        
        X_reg_in = [[c_info["ContinentId"], c_info["RegionId"], c_info["CountryId"], visit_year, visit_month, a_info["AttractionId"], a_info["AttractionTypeId"], pred_mode_id]]
        pred_rating = reg_model.predict(X_reg_in)[0]
        
        st.success(f"**Predicted Visit Mode:** {mode_map.get(pred_mode_id, 'Couples')} | **Predicted Rating:** {pred_rating:.2f} / 5.0")
