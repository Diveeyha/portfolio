import streamlit as st

home_page = st.Page("app_pages/Home.py", title="Home", icon="🏠", default=True)
eBird_weather = st.Page("app_pages/eBird_weather.py", title="eBird Weather", icon="💨")
binary_classifier = st.Page("app_pages/Binary_Classifier.py", title="Binary Classifier", icon="📊")

pages = {
    "Main": [home_page, eBird_weather, binary_classifier]
}

pg = st.navigation(pages, position="top")
st.sidebar.divider()
pg.run()
