# Racial Bias in Journalism — ML Analysis

Analysis of sentiment and language patterns across 30,000+ crime news articles to detect racial bias in coverage across major US outlets. Presented at the Santa Clara County Science Fair, where it received a **Certificate of Achievement** and a **special award** from a Computer Engineering PhD judge on the science fair board.

---

## Research Question

Do news articles about crime suspects of color exhibit measurably different sentiment and language patterns than articles about white suspects, controlling for crime type and severity?

---

## Key Finding

Articles about suspects of color had **lower mean sentiment scores** across crime categories compared to articles about white suspects in equivalent crime contexts. The logistic regression model consistently associated these articles with more negative language — a pattern that held across crime types, severity levels, and outlet political leaning.

---

## Dataset

- **Size:** 30,000+ articles
- **Sources:** GDELT (Global Database of Events, Language, and Tone) and News API
- **Collection period:** 2022–2024
- **Crime categories analyzed:** Arson, Assault/Battery, Child Abuse/Endangerment, Domestic Violence, Drug-Related Crime, Fraud/Financial Crime, Kidnapping/Abduction, Murder/Homicide, Public Order Offense, Robbery, Sexual Assault/Rape, Terrorism, Theft/Larceny, Weapon Offense
- **Racial categories:** White, Black, Hispanic, Asian

> Full article text is not included in this repository due to copyright. Data was collected from publicly accessible news sources via GDELT and News API.

---

## Methods

### Data Collection
- Articles collected via GDELT event database and News API
- Filtered for US crime coverage with identified suspect race
- Deduplicated and preprocessed for analysis

### Sentiment Analysis
- Sentence-level and article-level sentiment scoring
- Comparisons across race, crime type, severity, and outlet political leaning
- Pairwise analysis: White vs. Black, White vs. Hispanic, White vs. Asian

### Logistic Regression
- Trained to classify article race framing based on language features
- Feature weights extracted to identify terms most predictive of racial framing
- Validated across crime type subgroups

### Random Forest
- Ensemble classifier for cross-validation of logistic regression findings
- Feature importance analysis

### BERT
- Contextual sentiment modeling using transformer-based architecture
- Applied to capture nuanced language patterns beyond lexical sentiment

---

## Repository Structure

```
├── MainDataCollectionPipeline.py       # End-to-end data collection
├── SentimentAnalysis/                  # Core sentiment analysis scripts
├── SentimentAnalysisScripts/           # Extended analysis by subgroup
├── LogisticRegressionScripts/          # LR model and feature weight extraction
├── RandomForestModel/                  # Random forest classifier
├── BERTModel/                          # BERT-based sentiment modeling
├── PairwiseWhiteVsOthersGraphs/        # Pairwise comparison visualizations
├── RacevCrimeTypeGraphs/               # Sentiment by race and crime type
├── RacevSeverityGraphs/                # Sentiment by race and crime severity
├── violin_plots/                       # Distribution plots by crime category
├── media-bias-scrubbed-results.csv     # Outlet political leaning data
├── date_range_summary.json             # Dataset date range metadata
└── poster.pdf                          # Full research poster
```

---

## Selected Visualizations

Violin plots, heatmaps, logistic regression feature weight graphs, and pairwise sentiment comparisons are available in the visualization folders above.

---

## Authors

**Max Asmar** — data collection, modeling, sentiment analysis, visualization
*Research conducted in collaboration with Arjun Mukherjee*

---

## Recognition

- Certificate of Achievement — Santa Clara County Science Fair
- Special Award — presented by a Computer Engineering PhD judge on the science fair board
