import streamlit as st

home_page = st.Page("app_pages/Home.py", title="Home", icon="🏠", default=True)
eBird_weather = st.Page("app_pages/eBird_weather.py", title="eBird Weather", icon="💨")
binary_classifier = st.Page("app_pages/Binary_Classifier.py", title="Binary Classifier", icon="🍄")
thrushes = st.Page("app_pages/Thrushes.py", title="Path Analysis", icon="🐦")
warblers = st.Page("app_pages/Warblers.py", title="Likelihood-Ratio Test", icon="🕊️")

pages = [eBird_weather, binary_classifier]

pg = st.navigation(
    {
        "": [home_page],
        "Master's Thesis Work": [thrushes, warblers],
        "Mini-Projects": [eBird_weather, binary_classifier]        
    }
    , position="top"    
)

#Draw custom nav FIRST in the sidebar
#with st.sidebar:
#    for page in pages:
#        st.page_link(page)
#    st.divider()

pg.run()
