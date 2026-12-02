import streamlit as st

st.page_link("Home.py", label="Home", icon="🏠")
st.page_link("pages/base.py", label="Bird ID", icon="1️⃣")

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
