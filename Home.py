import streamlit as st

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
