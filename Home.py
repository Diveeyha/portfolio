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

pages = {
    "Your account": [
        st.Page("create_account.py", title="Create your account"),
        st.Page("manage_account.py", title="Manage your account"),
    ],
    "Resources": [
        st.Page("learn.py", title="Learn about us"),
        st.Page("trial.py", title="Try it out"),
    ],
}

pg = st.navigation(pages)
pg.run()
