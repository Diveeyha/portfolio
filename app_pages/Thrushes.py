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
            return base64.b64encode(buffer.getvalue()).decode()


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
    return input_df.to_html(escape=False, index=False, header=False).replace("\\n", "<br>")


st.header("Path Analysis", text_alignment="center")
#st.subheader("Evaluating the impacts of season, timing, and age on the energetic condition of Catharus thrushes at a northern stopover site")
st.write("I used Confirmatory Path Analysis to study the direct and indirect effects of season, capture date, hour captured, and age on the energetic condition (SMI)" 
    "of Catharus thrushes (Hemit Thrush, Swainson's Thrush, and Veery). We chose CPA over other modeling techniques to examine not only the direct effects on SMI but",
    "also the indirect effects to see if the variation explained by the explanatory variable was due entirely or in part to the",
    "mediating variable and to determine the direct effects independent of any indirect effects.")

st.text("""
I wrote my own program using R to:
• clean, screen, and validate 35 seasons of bird banding data  
• conduct exploratory data analysis 
    • prove season as a significant grouping variable using multi-group analysis (lavaan package) 
    • verify that each model met the assumptions for linear regressions or a linear mixed-effects model
        • Linearity confirmed via Residuals vs. Fitted plots (base R package). 
        • Homoscedasticity in each model with Scale-Location plots (base R package)
        • Normality of the Residuals via Q-Q plots (base R package) 
        • Multicollinearity via VIF values (semEff package)
• calculate variables essential to the analysis
    • SMI = Mass of individual * (Mean wing chord of entire population/Wing chord of individual)^[(Slope/R), 
    where R and Slope are from regression of population (Unflattened wing chord: Body mass)]
    • Assign variables to data including 1-35 seasons, spring vs autumn, Julian capture date and the median date, etc.
    • Confirmatory path analysis models with migratory period as a random effect for each species (piecewiseSEM and nlme packages)
        • Fisher’s C goodness-of-fit statistic to assess model fit
        • standardized effect, used to make direct within model path comparisons to determine relative impacts of the variables
        • unstandardized coefficients were used to make comparisons between models
        • Conditional - Marginal R2 = Variation explained by the Random effect (improved models by an additional 1-6%)
    • Welch’s t-test to make across season and age class comparisons of energetic condition (SMI)
        • Large sample approximately normal via central limit theorem (3,830 Hermit Thrushes, 3,145 Swainson’s Thrushes, and 536 Veeries.)
""")


st.caption("For more information see this document or request a copy https://www.tandfonline.com/doi/full/10.1676/22-00073")


st.subheader("Examples (Swainson's Thrush)")
title = "Change in Energetic Condition Based on Capture Date"

# Use the relative path inside your repo instead of the raw.githubusercontent URL
local_img_path = "app_pages/Masters_files/DOA_to_SMI-SWTH.png"

# Use your existing image_formatter() to encode it as base64
img_html = image_formatter(local_img_path)

# Combine title and formatted image (adjust width via a wrapper div if needed)
cell_content = f"<div style='width: 400px;'><b>{title}</b><br>{img_html}</div>"

df1 = pd.DataFrame({"Outer": [cell_content]})
html_view1 = convert_df(df1)
st.markdown(html_view1, unsafe_allow_html=True)
#img_url = "https://raw.githubusercontent.com/Diveeyha/portfolio/main/app_pages/Masters_files/DOA_to_SMI-SWTH.png"

# Combine text and HTML <img> tag into one single string inside the list
#cell_content = f"<b>{title}</b><br><img src='{img_url}' width='400'>"

#df1 = pd.DataFrame({"Outer": [cell_content]})
#html_view1 = convert_df(df1)
#st.markdown(html_view1, unsafe_allow_html=True)

df2 = pd.DataFrame(
      {
      'Outer': ["Energetic Condition Based on Age",
               "https://raw.githubusercontent.com/Diveeyha/portfolio/main/app_pages/Masters_files/Age_to_SMI-SWTH.png"
               ],
      }
)
html_view2 = convert_df(df2)
st.markdown(html_view2, unsafe_allow_html=True)

df3 = pd.DataFrame(
      {
      'Outer': ["Change in Energetic Condition Based on Hour Captured",
               "https://raw.githubusercontent.com/Diveeyha/portfolio/main/app_pages/Masters_files/Hour_to_SMI-SWTH.png"
               ],
      }
)
html_view3 = convert_df(df3)
st.markdown(html_view3, unsafe_allow_html=True)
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
