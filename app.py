import streamlit as st
import pandas as pd
import pickle

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("Twitter Fake Profile Detection")

abuse = st.number_input("No Of Abuse Report", min_value=0)
rejected = st.number_input("No Of Rejected Friend Requests", min_value=0)
not_acc = st.number_input("No Of Friend Requests That Are Not Accepted", min_value=0)
friends = st.number_input("No Of Friends", min_value=0)
followers = st.number_input("No Of Followers", min_value=0)
likes = st.number_input("No Of Likes To Unknown Account", min_value=0)
comments = st.number_input("No Of Comments Per Day", min_value=0)

if st.button("Predict"):
    data = pd.DataFrame({
        "No Of Abuse Report": [abuse],
        "No Of Rejected Friend Requests": [rejected],
        "No Of Friend Requests That Are Not Accepted": [not_acc],
        "No Of Friends": [friends],
        "No Of Followers": [followers],
        "No Of Likes To Unknown Account": [likes],
        "No Of Comments Per Day": [comments]
    })

    result = model.predict(data)

    if result[0] == 1:
        st.error("Fake Account")
    else:
        st.success("Real Account")