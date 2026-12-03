import streamlit as st

home_page = st.Page("app_pages/Home.py", title="Dashboard Home", icon="🏠", default=True)
bird_ID = st.Page("app_pages/base.py", title="Bird ID", icon="📁")
binary_classifier = st.Page("app_pages/Binary_Classifier.py", title="Binary Classifier", icon="📊")

pg = st.navigation({
    "Main": [home_page, bird_ID],
    "Admin": [binary_classifier],
})

# Optional: Elements placed here appear on EVERY page
st.sidebar.text("Shared Sidebar Element")

# Run the selected page
pg.run()
