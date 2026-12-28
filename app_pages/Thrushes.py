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


st.header("Confirmatory Path Analysis")
#st.subheader("Evaluating the impacts of season, timing, and age on the energetic condition of Catharus thrushes at a northern stopover site")
st.caption("I studied the direct and indirect effects of season, capture date, hour captured, and age on the energetic condition (SMI) of Catharus thrushes (Hemit Thrush, Swainson's Thrush, and Veery)." )
st.markdown("""
Here is a properly formatted list:

* First item
* Second item
  * Indented sub-item
* Third item
""")
st.markdown("
I wrote my own program using R to:  \n
    - clean, screen, and validate 35 seasons of bird banding data  \n- conducted exploratory data analysis  \n- Welch’s t-test to make across season and age class comparisons of energetic condition (SMI)
")
st.caption("Cleaned up 35 seasons of data")

st.caption("we were able to use path analysis to analyze the direct and indirect effects on SMI and develop a") 
st.caption("better understanding of how the factors in our models work together as a whole, rather than analyzing them separately,") 
st.caption("as is common with other statistical analyses (e.g., simple linear regression and general linear models).") 
st.caption("Conceptualizing complicated systems comprehensively and coherently is one of the many strengths of path analysis") 
st.caption("and why it makes for an excellent tool for analyzing ecological systems.")

st.caption("We used path analysis to study the effects of season, capture date,hour captured, and age on the variation in the")
st.caption("energetic condition in each Catharus thrush species. Path analysis, a type of structural equation modeling, can be used")
st.caption("to model complex ecological systems that include hypothesized direct and indirect effects arranged in a network of interrelated")
st.caption("variables")

st.caption("We chose to use path analysis over other modeling techniques to examine not only the direct effects on SMI but")
st.caption("also the indirect effects to see if the variation explained by the explanatory variable was due entirely or in part to the") 
st.caption("mediating variable and to determine the direct effects independent of any indirect effects.")

st.caption("3,830 Hermit Thrushes, 3,145 Swainson’s Thrushes, and 536 Veeries. We compiled data by season for") 
st.caption("all years because analyzing interannual variation was not of interest to this study.")

st.caption("Capture date was standardized to compare spring and autumn and was found by subtracting a bird’s")
st.caption("capture day from the median passage day for that season (as in Holzschuh and Deutschlander 2016). ")
st.caption("We used the differences between the Julian capture date and the median date (with zero being equal to the ")
st.caption("median capture date by season for each species) for the analyses.")

st.caption("We calculated energetic condition based on a scaled mass index (SMI) of body condition for each")
st.caption("bird (Peig and Green 2009, 2010): SMI 5 Mass of the individual * (Mean wing chord of the entire population/")
st.caption("Wing chord of the individual)^(Slope/R), where R and Slope are from the standardized major axis regression") 
st.caption("of the population (Unflattened wing chord: Body mass). The SMI was used to estimate each individual’s mass")
st.caption("to reflect what it would be if their body size (i.e., unflattened wing chord) were equal to the population") 
st.caption("mean. Using a body size–corrected mass enabled us to directly compare each individual’s energetic condition") 
st.caption("within the population sample for each species")
#Capture date was standardized to compare spring and autumn using a median date, calculated for each season by year 
#(as in Holzschuh and Deutschlander 2016). We used the differences between the Julian capture date and the median date 
#(with zero being equal to the median capture date by season for each species) for the analyses. Each migratory period 
#was also assigned a unique value (i.e., 1-35) that differentiated it from another (i.e., the first migratory period 
#was autumn 1999, the second was spring 2000, the third was autumn 2000, and so on). This variable was used as a 
#random effect to account for environmental variation that may have been present between migratory periods. 

#We used Welch’s t-test to make across season and age class comparisons of energetic condition (SMI) for each species 
#because it is robust to unequal sample sizes and does not assume homogeneity of the variance (Moser and Stevens 1992). 
#Since we had large sample sizes, we could assume that our sample was approximately normally distributed based on the 
#central limit theorem (Lumley et al. 2002, Ghasemi and Zahediasl 2012). We evaluated all statistical significance 
#tests at α = 0.05. All statistical analyses (including path analysis model generation described below) were run in 
#R version 4.0.3 (R Core Team 2021).

#We tested season as a significant grouping variable for each model using multi-group analysis from the lavaan 
#package (Rosseel 2012) in R (R Core Team 2021). We chose to use lavaan for the multi-group analyses because 
#it provided the flexibility of implementation and informative results. All models for each species were 
#significantly different when comparing spring and autumn using multi-group estimation (HETH: χ2 = 82.2; df = 2, 
#8; P < 0.001; SWTH: χ2 = 131.2; df = 2, 8; P < 0.001; VEER: χ2 = 41.5; df = 2, 8; P < 0.001; Supplemental Table 1). 

#We did not use the coefficient results from the multi-group analyses to create our models because we wanted to 
#use a different approach to path analysis that would support mixed-effects modeling to include the migratory 
#period as a random effect (see below). Therefore, we chose to establish separate models by season using a 
#local estimation approach of path analysis (Grace et al. 2012) or confirmatory path analysis (CPA; Shipley 
#2009, Lefcheck 2016) implemented by the R packages piecewiseSEM (Lefcheck 2016) and nlme (Pinheiro et al. 2015). 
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
      'Outer': ["https://raw.githubusercontent.com/Diveeyha/portfolio/main/app_pages/Outer/DOA_to_SMI-SWTH.tiff",
               "https://raw.githubusercontent.com/Diveeyha/portfolio/main/app_pages/Outer/Age_to_SMI-SWTH.tiff",
               "https://raw.githubusercontent.com/Diveeyha/portfolio/main/app_pages/Outer/Hour_to_SMI-SWTH.tiff"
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
            © 2026-2027 Michelle Gianvecchio
        </div>
    """,
      unsafe_allow_html=True,
  )
