import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Rasvumise andmestiku analüüs", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv("ObesityDataSet.csv")
    df["BMI"] = df["Weight"] / (df["Height"] ** 2)
    return df

df = load_data()

st.title("Rasvumise andmestiku analüüs")
st.write(
    "Lihtne Streamlit töölaud, mis võtab kokku projekti olulisemad tulemused: "
    "andmestiku ülevaade, uuriv andmeanalüüs ja juhendatud masinõppe mudelite võrdlus."
)

# Sidebar filters
st.sidebar.header("Filtrid")
classes = sorted(df["NObeyesdad"].unique())
selected_classes = st.sidebar.multiselect(
    "Rasvumise klass",
    classes,
    default=classes
)

genders = sorted(df["Gender"].unique())
selected_genders = st.sidebar.multiselect(
    "Sugu",
    genders,
    default=genders
)

age_min = int(df["Age"].min())
age_max = int(df["Age"].max())
age_range = st.sidebar.slider("Vanusevahemik", age_min, age_max, (age_min, age_max))

filtered_df = df[
    (df["NObeyesdad"].isin(selected_classes)) &
    (df["Gender"].isin(selected_genders)) &
    (df["Age"].between(age_range[0], age_range[1]))
]

if filtered_df.empty:
    st.warning("Valitud filtritega ei leitud andmeid.")
    st.stop()

# Overview
st.header("1. Andmestiku ülevaade")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Ridu", filtered_df.shape[0])
col2.metric("Veerge", df.shape[1])
col3.metric("Puuduvaid väärtusi", int(filtered_df.isnull().sum().sum()))
col4.metric("Rasvumise klasse", filtered_df["NObeyesdad"].nunique())

st.subheader("Rasvumise klasside jaotus")
fig, ax = plt.subplots(figsize=(10, 5))
sns.countplot(data=filtered_df, x="NObeyesdad", order=classes, ax=ax)
ax.set_xlabel("Rasvumise klass")
ax.set_ylabel("Vaatluste arv")
plt.xticks(rotation=45, ha="right")
st.pyplot(fig)

# EDA
st.header("2. Uuriv andmeanalüüs")

numeric_options = ["Age", "Height", "Weight", "BMI", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
selected_numeric = st.selectbox("Vali arvuline tunnus boxploti jaoks", numeric_options)

fig, ax = plt.subplots(figsize=(10, 5))
sns.boxplot(data=filtered_df, x="NObeyesdad", y=selected_numeric, order=classes, ax=ax)
ax.set_xlabel("Rasvumise klass")
ax.set_ylabel(selected_numeric)
plt.xticks(rotation=45, ha="right")
st.pyplot(fig)

st.write(
    "Boxplot aitab hinnata, kas valitud tunnuse väärtused erinevad rasvumise klasside lõikes. "
    "Näiteks Weight ja BMI puhul on seos tavaliselt väga tugev, kuid elustiilitunnuste puhul on seosed nõrgemad."
)

categorical_options = ["Gender", "family_history_with_overweight", "FAVC", "CAEC", "SMOKE", "SCC", "CALC", "MTRANS"]
selected_category = st.selectbox("Vali kategooriline tunnus", categorical_options)

fig, ax = plt.subplots(figsize=(10, 5))
sns.countplot(data=filtered_df, x=selected_category, hue="NObeyesdad", ax=ax)
ax.set_xlabel(selected_category)
ax.set_ylabel("Vaatluste arv")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Rasvumise klass", bbox_to_anchor=(1.05, 1), loc="upper left")
st.pyplot(fig)

st.write(
    "Kategooriliste tunnuste graafik aitab võrrelda, kuidas erinevad elustiili- ja tervisekäitumise tunnused "
    "jaotuvad rasvumise klasside vahel."
)

# Model results
st.header("3. Juhendatud masinõppe mudelite võrdlus")
st.write(
    "Juhendatud mudelites eemaldati Weight ja Height, et hinnata, kui hästi saab rasvumise klassi ennustada "
    "peamiselt elustiili- ja tervisekäitumise tunnuste põhjal."
)

results = pd.DataFrame({
    "Mudel": ["Mitmene regressioon", "Decision Tree", "KNN", "Random Forest"],
    "Mõõdik": ["R²", "Accuracy", "Accuracy", "Accuracy"],
    "Tulemus": [0.558, 0.644, 0.787, 0.825]
})

st.dataframe(results, use_container_width=True)

fig, ax = plt.subplots(figsize=(8, 4))
sns.barplot(data=results, x="Mudel", y="Tulemus", ax=ax)
ax.set_ylim(0, 1)
ax.set_ylabel("Tulemus")
plt.xticks(rotation=25, ha="right")
st.pyplot(fig)

st.write(
    "Mudelite võrdluses saavutas parima tulemuse Random Forest. See viitab sellele, et keerukam mudel suudab "
    "paremini tabada mitme elustiili- ja tervisekäitumise tunnuse koosmõju."
)

# Optional simple feature importance summary from project results
st.subheader("Olulisemad tunnused Random Forest mudelis")
importance = pd.DataFrame({
    "Tunnus": ["Age", "FCVC", "FAF", "NCP", "CH2O", "TUE", "family_history_with_overweight"],
    "Selgitus": [
        "vanus",
        "köögiviljade tarbimise sagedus",
        "füüsiline aktiivsus",
        "põhitoidukordade arv",
        "vee tarbimine",
        "ekraaniaeg",
        "perekondlik ülekaalu ajalugu"
    ]
})
st.table(importance)

st.header("4. Kokkuvõte")
st.write(
    "Dashboardi põhjal on näha, et rasvumise klassiga on kõige tugevamalt seotud kehamõõtmed, eriti Weight ja BMI. "
    "Kuna need annaksid mudelitele liiga otsese vihje, eemaldati need juhendatud mudelitest. "
    "Ilma otseste kehamõõtmeteta töötasid mudelid mõõduka kuni hea täpsusega, mis näitab, et ka elustiili- ja "
    "tervisekäitumise tunnused sisaldavad rasvumise klassi kohta olulist infot."
)
