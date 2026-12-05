import streamlit as st

home_page = st.Page("app_pages/Home.py", title="Home", icon="🏠", default=True)
bird_ID = st.Page("app_pages/base.py", title="Bird ID", icon='🐦')
binary_classifier = st.Page("app_pages/Binary_Classifier.py", title="Binary Classifier", icon="📊")

pg = st.navigation({
    "Main": [home_page, bird_ID, binary_classifier],
})

pg.run()

# Global Custom Copyright Footer (renders on all pages)
st.markdown(
    """
    <style>
        /* Custom Copyright Footer */
        .custom-footer {
            position: fixed;
            left: 0;
            bottom: 0;
            width: 100%;
            background-color: var(--background-color);
            color: gray;
            text-align: center;
            padding: 10px 0;
            font-size: 14px;
            z-index: 999;
        }
        /* Optional: adds padding to the bottom of the main page so content isn't covered by the fixed footer */
        .block-container {
            padding-bottom: 60px;
        }
    </style>

    <div class="custom-footer">
        © 2026-2027 Michelle Gianvecchio | Built with Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.divider()
    st.write("Global Settings / Page Options")
