import streamlit as st

home_page = st.Page("app_pages/Home.py", title="Home", icon="🏠", default=True)
eBird_weather = st.Page("app_pages/eBird_weather.py", title="eBird Weather", icon="💨")
binary_classifier = st.Page("app_pages/Binary_Classifier.py", title="Binary Classifier", icon="🍄")
thrushes = st.Page("app_pages/Thrushes.py", title="Thrushes", icon="🕊️")

pages = [home_page, eBird_weather, binary_classifier, thrushes]

pg = st.navigation(pages, position="hidden")

#Draw custom nav FIRST in the sidebar
with st.sidebar:
    for page in pages:
        st.page_link(page)
    st.divider()

pg.run()
