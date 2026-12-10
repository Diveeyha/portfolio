import streamlit as st

st.set_page_config(page_title="My Streamlit App",page_icon="🎈")

st.title("🎈 My Streamlit App")
st.write("Welcome to your starter page.")

name = st.text_input("Enter your name")
if st.button("Greet"):
  if name:
    st.success(f"Hello, {name}!")
  else:
    st.warning("Please enter a name first.")


    
    st.markdown(
      """
        <style>
                /* Hide default Streamlit elements */
                #MainMenu {visibility: hidden;}
                body {text-align: center}
                p {text-align: center} 
                button {float: center} 

                [data-testid=stSidebarUserContent] {
                    margin-top: -75px;
                }
                hr:first-child {
                    margin-top: -0.5rem;
                    margin-bottom: -0.5rem;
                }

                [data-testid=stHorizontalBlock]{
                    gap: 0rem
                }
                [data-testid=stForm] [data-testid=stHorizontalBlock] 
                [data-testid=stHorizontalBlock] [data-testid=column]
                {
                    width: calc(25% - 1rem) !important;
                    flex: 1 1 calc(25% - 1rem) !important;
                    min-width: calc(20% - 1rem) !important;
                }

                .block-container {
                    padding-top: 1.3rem;
                    padding-bottom: 5rem;
                }

                [data-testid="stMetricLabel"] {
                    justify-content: center;
                }
                .stRadio [role=radiogroup]{
                    align-items: center;
                    justify-content: center;
                }
                [data-testid="stMetric"] label {
                    width: fit-content;
                    margin: auto;
                }
                
                /* Custom Copyright Footer */
                .custom-footer {
                    position: fixed;
                    left: 0;
                    bottom: 0;
                    width: 100%;
                    background-color: var(--st-background-color, #ffffff);
                    color: gray;
                    text-align: left;
                    padding: 10px 1.5rem;
                    font-size: 14px;
                    z-index: 999999;
                    transition: left 0.3s ease, width 0.3s ease; /* Smooth shift when sidebar toggles */
                }

                /* Desktop screens: offset by Streamlit's default sidebar width (21rem) */
                @media (min-width: 768px) {
                    /* When sidebar is expanded */
                    body:has([data-testid="stSidebar"][aria-expanded="true"]) .custom-footer {
                    left: 21rem;
                    width: calc(100% - 21rem);
                }

                /* When sidebar is collapsed */
                    body:has([data-testid="stSidebar"][aria-expanded="false"]) .custom-footer {
                    left: 0;
                    width: 100%;
                }
            

        </style>

        <div class="custom-footer">
            © 2026-2027 Michelle Gianvecchio
        </div>
    """,
      unsafe_allow_html=True,
  )
