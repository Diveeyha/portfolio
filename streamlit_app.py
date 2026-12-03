import streamlit as st

page = st.navigation(
    [
    st.Page("pages/Home.py", title="Dashboard Home", icon="🏠", default=True),
    st.Page("pages/base.py", title="Bird ID", icon="📁"),
    st.Page("pages/Binary_Classifier.py", title="Binary Classifier", icon="📊"),
]

pg = st.navigation(pages)
pg.run()
