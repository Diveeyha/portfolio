import streamlit as st

pages = [
    st.Page("home.py", title="Dashboard Home", icon="🏠", default=True),
    st.Page("pages/1_data_upload.py", title="Upload Data", icon="📁"),
    st.Page("pages/2_model_results.py", title="View Results", icon="📊"),
]

pg = st.navigation(pages)
pg.run()

st.set_page_config(
    page_title="My Streamlit App",
    page_icon="🎈",
    layout="centered",
)

st.title("🎈 My Streamlit App")
st.write("Welcome to your starter page.")

name = st.text_input("Enter your name")
if st.button("Greet"):
  if name:
    st.success(f"Hello, {name}!")
  else:
    st.warning("Please enter a name first.")
