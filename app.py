import streamlit as st
import pandas as pd
import scipy.sparse as sparse
import pickle
import plotly.express as px
import numpy as np

st.set_page_config(layout="wide")
st.title("RecSys Evaluation Dashboard")

metrics = pd.read_csv('metrics.csv')
user_item = sparse.load_npz('user_item.npz')

with open('als_model.pkl', 'rb') as f:
    model = pickle.load(f)

col1, col2 = st.columns(2)
col1.metric("Precision@10", f"{metrics.loc[0, 'Value']:.4f}")
col2.metric("MAP@10", f"{metrics.loc[1, 'Value']:.4f}")

st.divider()

interactions = pd.read_csv('interactions.csv')
user_activity = interactions.groupby('user_id')['count'].sum().reset_index()

fig1 = px.histogram(user_activity, x='count', nbins=50, log_y=True)
st.plotly_chart(fig1, use_container_width=True)

user_id = st.number_input("User ID", min_value=0, max_value=user_item.shape[0]-1, value=0)

ids, scores = model.recommend(user_id, user_item[user_id], N=10, filter_already_liked_items=True)

rec_df = pd.DataFrame({'Item_ID': ids, 'Score': scores})
st.table(rec_df)