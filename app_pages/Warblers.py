import streamlit as st
import base64
from io import BytesIO
import re
from urllib.parse import quote
import numpy as np
import requests
from PIL import Image
import pandas as pd


def image_to_base64(img):
    if img:
        with BytesIO() as buffer:
            img.save(buffer, format="PNG")  # 'png' or 'tiff'
            return base64.b64encode(buffer.getvalue()).decode("utf-8")


def image_formatter(path_or_url):
  try:
    if path_or_url.startswith("http"):
      # Fetch external web URLs
      safe_url = quote(path_or_url, safe=":/")
      response = requests.get(safe_url)
      response.raise_for_status()
      current_image = Image.open(BytesIO(response.content))
    else:
      # Read directly from your cloned repo on Streamlit's server
      current_image = Image.open(path_or_url)

    if current_image.mode not in ("RGB", "RGBA", "L"):
      current_image = current_image.convert("RGB")

    image_link = (
        '<img'
        f' src="data:image/png;base64,{image_to_base64(current_image)}"'
        ' style="width:100%">'
    )
    return f'<p style="color:Gray; font-size: 0.75em;">{image_link}</p>'
  except Exception as e:
    st.error(f"Error loading {path_or_url}: {e}")
    return ""
      

# def sci_name_formatter(txt):
#     return display( HTML( df.to_html().replace("\\n","<br>") ) )

# @st.cache_data
def convert_df(input_df):
    return input_df.to_html(escape=False, formatters=dict(Outer=image_formatter),
                            index=False, header=False).replace("\\n", "<br>")


st.header("Likelihood-Ratio Test")
#st.subheader("Evaluating the impacts of season, timing, and age on the energetic condition of Catharus thrushes at a northern stopover site")
st.write("Warblers")
st.caption("For more information see this document or request a copy "https://www.tandfonline.com/doi/full/10.1676/20-00103")
st.divider()


df2 = pd.DataFrame(
      {
      'Species': ["blah",],
      'Outer': ["https://raw.githubusercontent.com/Diveeyha/portfolio/main/app_pages/Masters_files/SMI_Change_vs._Time_Held.tiff",
               ],
      }
)
st.subheader("Swallowtails (Papilionidae)")
html_view2 = convert_df(df2)
st.markdown(html_view2, unsafe_allow_html=True)
st.markdown("#")


st.markdown(
      """
        <style>
                /* Hide default Streamlit elements */
                #MainMenu {visibility: hidden;}
                body {text-align: center}
                p {text-align: center} 
                button {float: center} 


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
                    padding-top: 3.5rem;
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
                }

                /* When sidebar is collapsed */
                    body:has([data-testid="stSidebar"][aria-expanded="false"]) .custom-footer {
                    left: 0;
                    width: 100%;
                }
            

        </style>

        <div class="custom-footer">
            © 2026-2027 Michelle Gianvecchio. All content & media reserved.
        </div>
    """,
      unsafe_allow_html=True,
  )
