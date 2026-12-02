import streamlit as st

pages = [
    st.Page("home.py", title="Dashboard Home", icon="🏠", default=True),
    st.Page("pages/1_data_upload.py", title="Upload Data", icon="📁"),
    st.Page("pages/2_model_results.py", title="View Results", icon="📊"),
]

pg = st.navigation(pages)
pg.run()
