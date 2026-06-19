import streamlit as st
import joblib
import numpy as np
import pickle
import pandas as pd
from cluster_category import kmeans_npca, dbscan_npca

st.markdown(
    """
    <style>
    .stApp {
        background-color: #d24dff;
        color: white;   /* default text color */
    }

    div[data-testid="stRadio"] div[role="radiogroup"] label span p {
        color: brown !important;
        font-weight: 600;
    }
    
    </style>
    """,
    unsafe_allow_html=True
)

pt = pickle.load(open("power_transformer1.pkl", "rb")) #Power Transformer
scaler = pickle.load(open("standardscaler1.pkl", "rb")) #Standard Scaler
model_kmeans_npca = pickle.load(open("kmeans_npca1.pkl", "rb")) #KMeans Model
le = pickle.load(open("le_gender1.pkl", "rb")) #Label Encoder

model_dbscan_pca = pickle.load(open("dbscan_pca1.pkl", "rb")) #DBSCAN Model
model_dbscan_npca = pickle.load(open("dbscan_npca1.pkl", "rb")) #DBSCAN Model

model_hier_pca = pickle.load(open("hier_pca1.pkl", "rb")) #Hierarchical Clustering Model
model_hier_npca = pickle.load(open("hier_npca1.pkl", "rb")) #Hierarchical Clustering Model

model_kmeans_pca = pickle.load(open("kmeans_pca1.pkl", "rb")) #KMeans Model

pca = pickle.load(open("pca1.pkl", "rb")) #PCA Model


st.title("Social Network Profile Clustering")
st.write("This application clusters social network profiles based on their attributes using a KMeans model. Please select the attributes of the profile to see which cluster it belongs to.")   

st.write("Please select the following attributes of the profile:")

# Define the options for each attribute
gradyear = st.slider(
    "Graduation Year",
    min_value=2006,
    max_value=2030,
    value=2015  # default value
)

gender = st.radio(
    "Gender",
    options=["M", "F"],
    horizontal=True
)

age = st.slider(
    "Age",
    min_value=10,
    max_value=20,
    value=15
)

NumberOffriends = st.text_input("Number of Friends", value="100")

# Convert binary categories to numeric counts (default 0, increment 1)
basketball = st.number_input("Basketball", min_value=0, step=1, value=0)
football = st.number_input("Football", min_value=0, step=1, value=0)
soccer = st.number_input("Soccer", min_value=0, step=1, value=0)
softball = st.number_input("Softball", min_value=0, step=1, value=0)
volleyball = st.number_input("Volleyball", min_value=0, step=1, value=0)
swimming = st.number_input("Swimming", min_value=0, step=1, value=0)
cheerleading = st.number_input("Cheerleading", min_value=0, step=1, value=0)
baseball = st.number_input("Baseball", min_value=0, step=1, value=0)
tennis = st.number_input("Tennis", min_value=0, step=1, value=0)
sports = st.number_input("Sports", min_value=0, step=1, value=0)
cute = st.number_input("Cute", min_value=0, step=1, value=0)
sex = st.number_input("Sex", min_value=0, step=1, value=0)
sexy = st.number_input("Sexy", min_value=0, step=1, value=0)
hot = st.number_input("Hot", min_value=0, step=1, value=0)
kissed = st.number_input("Kissed Someone", min_value=0, step=1, value=0)
dance = st.number_input("Danced", min_value=0, step=1, value=0)
band = st.number_input("Band", min_value=0, step=1, value=0)
marching = st.number_input("Marching Band", min_value=0, step=1, value=0)
music = st.number_input("Music", min_value=0, step=1, value=0)
rock = st.number_input("Rock Music", min_value=0, step=1, value=0)
god = st.number_input("Belief in God", min_value=0, step=1, value=0)
church = st.number_input("Church Attendance", min_value=0, step=1, value=0)
jesus = st.number_input("Belief in Jesus", min_value=0, step=1, value=0)
bible = st.number_input("Belief in Bible", min_value=0, step=1, value=0)
hair = st.number_input("Stylish Hair", min_value=0, step=1, value=0)
dress = st.number_input("Stylish Dress", min_value=0, step=1, value=0)
blonde = st.number_input("Blonde Hair", min_value=0, step=1, value=0)
mall = st.number_input("Mall Visits", min_value=0, step=1, value=0)
shopping = st.number_input("Shopping", min_value=0, step=1, value=0)
clothes = st.number_input("Clothes", min_value=0, step=1, value=0)
hollister = st.number_input("Hollister", min_value=0, step=1, value=0)
abercrombie = st.number_input("Abercrombie", min_value=0, step=1, value=0)
die = st.number_input("Suicide Attempts", min_value=0, step=1, value=0)
death = st.number_input("Death", min_value=0, step=1, value=0)
drunk = st.number_input("Drinking Addiction", min_value=0, step=1, value=0)
drugs = st.number_input("Into Drugs", min_value=0, step=1, value=0)


if st.button("Create DataFrame"):
    try:
        num_friends = int(NumberOffriends)
    except Exception:
        num_friends = 0

    values = [
        gradyear,
        gender,
        age,
        num_friends,
        basketball,
        football,
        soccer,
        softball,
        volleyball,
        swimming,
        cheerleading,
        baseball,
        tennis,
        sports,
        cute,
        sex,
        sexy,
        hot,
        kissed,
        dance,
        band,
        marching,
        music,
        rock,
        god,
        church,
        jesus,
        bible,
        hair,
        dress,
        blonde,
        mall,
        shopping,
        clothes,
        hollister,
        abercrombie,
        die,
        death,
        drunk,
        drugs,
    ]

    cols = ['gradyear', 'gender', 'age', 'NumberOffriends', 'basketball',
       'football', 'soccer', 'softball', 'volleyball', 'swimming',
       'cheerleading', 'baseball', 'tennis', 'sports', 'cute', 'sex', 'sexy',
       'hot', 'kissed', 'dance', 'band', 'marching', 'music', 'rock', 'god',
       'church', 'jesus', 'bible', 'hair', 'dress', 'blonde', 'mall',
       'shopping', 'clothes', 'hollister', 'abercrombie', 'die', 'death',
       'drunk', 'drugs']

    df = pd.DataFrame([values], columns=cols)
    # Use the loaded label encoder to transform gender (don't refit)
    try:
        df['gender'] = le.transform(df['gender'])
    except Exception:
        # fallback mapping
        mapping = {'M': 0, 'F': 1}
        df['gender'] = df['gender'].map(mapping).fillna(0).astype(int)

    skewed_cols = ['gender',
        'age',
        'NumberOffriends',
        'basketball',
        'football',
        'soccer',
        'softball',
        'volleyball',
        'swimming',
        'cheerleading',
        'baseball',
        'tennis',
        'sports',
        'cute',
        'sex',
        'sexy',
        'hot',
        'kissed',
        'dance',
        'band',
        'marching',
        'music',
        'rock',
        'god',
        'church',
        'jesus',
        'bible',
        'hair',
        'dress',
        'blonde',
        'mall',
        'shopping',
        'clothes',
        'hollister',
        'abercrombie',
        'die',
        'death',
        'drunk',
        'drugs']
    
    df[skewed_cols] = pt.transform(df[skewed_cols])

    feature_order = ['gradyear', 'gender', 'age', 'NumberOffriends', 'basketball',
       'football', 'soccer', 'softball', 'volleyball', 'swimming',
       'cheerleading', 'baseball', 'tennis', 'sports', 'cute', 'sex', 'sexy',
       'hot', 'kissed', 'dance', 'band', 'marching', 'music', 'rock', 'god',
       'church', 'jesus', 'bible', 'hair', 'dress', 'blonde', 'mall',
       'shopping', 'clothes', 'hollister', 'abercrombie', 'die', 'death',
       'drunk', 'drugs']
    
    df = df[feature_order]
    input_scaled = scaler.transform(df)

    df_pca = pca.transform(input_scaled)

    predict_kmeans_npca = model_kmeans_npca.predict(input_scaled)  
    predict_dbscan_npca = model_dbscan_npca.fit_predict(input_scaled)
    #predict_hier_npca = model_hier_npca.fit_predict(input_scaled)

    #As Agglomerative clustering is not like K-Means. It builds a hierarchy by merging samples, so with only one sample there is nothing to merge.

    # Try predicting on PCA-space; if model expects original space, fall back to input_scaled
    try:
        predict_kmeans_pca = model_kmeans_pca.predict(df_pca)
        predict_dbscan_pca = model_dbscan_pca.fit_predict(df_pca)
        #
        used_space = 'pca'
    except Exception:
        try:
            predict_kmeans_pca = model_kmeans_pca.predict(input_scaled)
            predict_dbscan_pca = model_dbscan_pca.fit_predict(input_scaled)
            #Note: DBSCAN does not support .predict() for new unseen data. Unlike KMeans, it cannot directly assign a new sample to an existing cluster.
            #used_space = 'original'
        except Exception as e:
            st.error(f"KMeans PCA prediction failed: {e}")
            predict_kmeans_pca = [None]
            used_space = 'none'


    label_kmeans_npca = kmeans_npca(predict_kmeans_npca[0])
    label_dbscan_npca = dbscan_npca(predict_dbscan_npca[0])
    #label_hier_npca = hier_npca(predict_hier_npca[0])

    st.markdown(
                f"""
                <div style="
                    background-color:#e8f0ff;
                    padding:15px;
                    border-radius:10px;
                    border:2px solid #0B3D91;
                    color:#0B3D91;
                    font-size:18px;
                    font-weight:bold;
                    text-align:center;
                ">
                    Label KMeans (NPCA): {label_kmeans_npca} 
                    Label DBSCAN (NPCA): {label_dbscan_npca}

                    Label KMeans (PCA): {predict_kmeans_pca[0]}
                    Label DBSCAN (PCA): {predict_dbscan_pca[0]}
                   

                </div>
                """,
                unsafe_allow_html=True
            ) 

                    #Label KMeans (PCA): {predict_kmeans_pca[0]}
                    #Label DBSCAN (PCA): {predict_dbscan_pca[0]}
                 #(prediction used: {used_space} space)