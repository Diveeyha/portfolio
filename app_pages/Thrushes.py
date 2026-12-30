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
        • Linearity confirmed via fitted vs. model residual plots (base R package). 
        • Homogeneity of the residuals in each model with scale-location plots (base R package)
        • Normality via Q-Q plots (base R package) 
        • Multicollinearity via VIF values (semEff package)
• calculate variables essential to the analysis
    • SMI = Mass of individual * (Mean wing chord of entire population/Wing chord of individual)^[(Slope/R), 
    where R and Slope are from regression of population (Unflattened wing chord: Body mass)]
    • Assign variables to data including 1-35 seasons, spring vs autumn, Julian capture date and the median date, etc.
• Confirmatory path analysis models with migratory period as a random effect for each species (piecewiseSEM and nlme packages)
• Welch’s t-test to make across season and age class comparisons of energetic condition (SMI)
""")


st.caption("3,830 Hermit Thrushes, 3,145 Swainson’s Thrushes, and 536 Veeries." )

st.caption("of the population (Unflattened wing chord: Body mass). The SMI was used to estimate each individual’s mass")
st.caption("to reflect what it would be if their body size (i.e., unflattened wing chord) were equal to the population") 
st.caption("mean. Using a body size–corrected mass enabled us to directly compare each individual’s energetic condition") 
st.caption("within the population sample for each species")

#We calculated the strength and significance of pathways using estimated standardized and unstandardized path 
#coefficients. The standardization of path coefficients was determined using the standard deviation of the 
#estimated or unstandardized effect, making it possible to make direct within model path comparisons to 
#determine relative impacts of the variables (Grace and Bollen 2005). The unstandardized coefficients were 
#used to make comparisons between models because the calculated standard deviation of the data for each 
#variable within a model may not be equal between models. The unstandardized coefficient estimates relate to 
#the slope of the relationship between the predictor and response variable when all other pathways are held 
#constant (Grace and Bollen 2005). Additionally, we used Fisher’s C goodness-of-fit statistic to assess model 
#fit (Lefcheck 2016). A significant goodness-of-fit result (i.e., P < 0.05) and a large C value may indicate 
#a poor model fit, while a path model that fails to reject the null hypothesis and has a small test statistic 
#can be considered a good fit (i.e., P > 0.05; Grace et al. 2015, Lefcheck 2016). 
#Including mixed-effects in our models enabled us to create path models with migratory period as a random 
#effect. We chose to include a random effect because we expected there to be some variation among migratory 
#periods potentially caused by exogenous effects (e.g., weather) that were not solely a reflection of the 
#season. Marginal and conditional R2 values were used to determine how much the model contributed to the 
#variation in SMI with and without the random effect of season, respectively (Nakagawa and Schielzeth 2013). 
#We calculated the additional variation attributed by the random effect by finding the difference between the 
#variation explained by the fixed effects (marginal R2) and the variation explained by all effects (i.e., 
#fixed + random effects, conditional R2), which improved the R2 values for the variation in SMI explained 
#by an additional 1-6%.
#Since a CPA model is comprised of linear regressions that are analyzed independently of one another, it was 
#necessary to verify that each model met the assumptions of a linear mixed-effects model (Bates et al. 2015, 
#Lefcheck 2016, 2021). Linearity between each predictor variable and response variable was visually confirmed 
#via fitted vs. model residual plots created using the plot function from the base R package (test results 
#not given here; R Core Team 2021). We visually confirmed the homogeneity of the residuals in each model 
#with scale-location plots also created using base R (test results not shown; R Core Team 2021). Q-Q plots 
#created using the qqnorm function from the base R package demonstrated the normality of each model and 
#its corresponding random effect (test results not shown; R Core Team 2021). We calculated variance inflation 
#factor (VIF) values to test for multicollinearity with the semEff package in R (Murphy 2020). Because all 
#VIF values were between 1 and 1.5, multicollinearity was not present in any model (Fox and Monette 1992).
#Path analysis, like regression, does not have the power to prove causation. However, path analysis can be 
#used to evaluate how well the proposed model fits the data provided. We use the term “effects,” which 
#may imply causality; however, it is important to note that this is strictly an observational study with 
#the defined pathways representing “causal hypotheses” rather than true causality (Streiner 2005).

st.caption("For more information see this document or ask me directly for a copy https://www.tandfonline.com/doi/full/10.1676/22-00073")
df2 = pd.DataFrame(
      {
      'Species': ["blah", "IDK", "lalala"],
      'Outer': ["https://raw.githubusercontent.com/Diveeyha/portfolio/main/app_pages/Masters_files/DOA_to_SMI-SWTH.tiff",
               "https://raw.githubusercontent.com/Diveeyha/portfolio/main/app_pages/Masters_files/Age_to_SMI-SWTH.tiff",
               "https://raw.githubusercontent.com/Diveeyha/portfolio/main/app_pages/Masters_files/Hour_to_SMI-SWTH.tiff"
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
