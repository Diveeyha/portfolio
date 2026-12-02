import streamlit as st

pages = [
    st.Page("home.py", title="Dashboard Home", icon="🏠", default=True),
    st.Page("pages/base.py", title="Bird ID", icon="📁"),
    st.Page("pages/Butterfly-ID.py", title="Butterfly ID", icon="📊"),
    st.Page("pages/Binary-Classifier.py", title="Binary Classifier", icon="📊"),
]

pg = st.navigation(pages)
pg.run()
