import streamlit as st

home_page = st.Page("app_pages/Home.py", title="Home", icon="🏠", default=True)
#bird_ID = st.Page("app_pages/base.py", title="Bird ID", icon='🐦')
eBird_weather = st.Page("app_pages/eBird_weather.py", title="eBird Weather", icon="💨")
binary_classifier = st.Page("app_pages/Binary_Classifier.py", title="Binary Classifier", icon="📊")

pg = st.navigation({
    "Main": [home_page, eBird_weather, binary_classifier],
})

pg.run()
