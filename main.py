import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
import requests
from streamlit_lottie import st_lottie
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder

# ---------------- CONFIGURACIÓN DE PÁGINA ----------------
st.set_page_config(
    page_title="Proyecto: Preprocesamiento de Datasets",
    layout="wide",
    page_icon="🧠"
)

# ---------------- SCALER GLOBAL ----------------
scaler = StandardScaler()

# ---------------- FUNCIÓN PARA CARGAR LOTTIE ----------------
def load_lottie(url):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

# ---------------- ESTILOS GLOBALES ----------------
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&display=swap');

    h1 {
        font-family: 'Orbitron', sans-serif;
        color: #00ffff;
        text-align: center;
        font-size: 48px;
        text-shadow: 0 0 10px #00ffff, 0 0 20px #00ffff, 0 0 30px #00ffff;
    }

    h3 {
        font-family: 'Share Tech Mono', monospace;
        color: #CCCCCC;
        text-align: center;
        font-weight: 300;
        font-size: 22px;
    }

    .card {
        background: linear-gradient(145deg, #0f2027, #203a43, #2c5364);
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 0 25px rgba(0,255,255,0.3);
        transition: transform 0.4s, box-shadow 0.4s;
        font-family: 'Share Tech Mono', monospace;
        cursor: pointer;
    }

    .card:hover {
        transform: translateY(-10px) scale(1.05);
        box-shadow: 0 0 50px rgba(0,255,255,0.7), 0 0 80px rgba(0,255,255,0.4);
    }

    .card h3 {
        margin-bottom: 10px;
        font-size: 24px;
    }

    ul li {
        margin-bottom: 8px;
    }

    /* ---------------- MENU LATERAL ESTILO FUTURISTA ---------------- */
    .sidebar .sidebar-content {
        background: linear-gradient(to bottom, #0f2027, #203a43, #2c5364);
        color: #00ffff;
        font-family: 'Orbitron', sans-serif;
        padding: 20px;
    }

    .sidebar .sidebar-content h1, 
    .sidebar .sidebar-content h2, 
    .sidebar .sidebar-content h3 {
        color: #00ffff;
    }

    .sidebar .sidebar-content label {
        color: #00ffff;
        font-weight: bold;
        font-family: 'Share Tech Mono', monospace;
    }

    .sidebar .sidebar-content input, 
    .sidebar .sidebar-content select {
        background-color: #0f2027;
        color: #00ffff;
        border: 1px solid #00ffff;
    }

    .intro-img {
        display: block;
        margin-left: auto;
        margin-right: auto;
        width: 35%;
        border-radius: 15px;
        box-shadow: 0 0 30px rgba(0,255,255,0.4);
    }
    </style>
""", unsafe_allow_html=True)

# ---------------- MENÚ LATERAL ----------------
st.sidebar.markdown("""
    <div style='text-align:center; font-size:22px; font-weight:bold; color:#00ffff; font-family: "Orbitron", sans-serif; margin-bottom:20px;'>
        📂 Menú de Ejercicios
    </div>
""", unsafe_allow_html=True)

opcion = st.sidebar.radio(
    "",
    ("Inicio", "Ejercicio 1: Titanic", "Ejercicio 2: Student Performance", "Ejercicio 3: Iris")
)

# ---------------- PORTADA / INICIO ----------------
if opcion == "Inicio":
    # Título principal
    st.markdown("<h1>🧠 Proyecto de Preprocesamiento de Datasets</h1>", unsafe_allow_html=True)
    st.markdown("<h3>Explora tres ejercicios interactivos de análisis y preparación de datos</h3>", unsafe_allow_html=True)
    st.markdown("<hr style='border:1px solid #444444'>", unsafe_allow_html=True)

    # Animación Lottie futurista
    lottie_url = "https://assets3.lottiefiles.com/packages/lf20_jcikwtux.json"
    lottie_json = load_lottie(lottie_url)
    if lottie_json:
        st_lottie(lottie_json, height=250, key="brain_animation")

    # Cards de ejercicios futuristas
    st.markdown("""
    <div style='display:flex; justify-content:space-around; margin-top:30px; flex-wrap:wrap; gap:20px;'>
        <div class='card' style='color:#00ffff;'>
            <h3>Titanic</h3>
            <p>Predicción de supervivencia de pasajeros.</p>
        </div>
        <div class='card' style='color:#FFD700;'>
            <h3>Student Performance</h3>
            <p>Predicción de la nota final (G3) de los estudiantes.</p>
        </div>
        <div class='card' style='color:#32CD32;'>
            <h3>Iris</h3>
            <p>Visualización y análisis de características estandarizadas.</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Beneficios / explicación
    st.markdown("""
    <div style='margin-top:40px; font-size:16px; color:#AAAAAA; line-height:1.8; font-family: "Share Tech Mono", monospace;'>
        Cada sección incluye:
        <ul>
            <li>Limpieza y preparación de datos</li>
            <li>Codificación de variables categóricas</li>
            <li>Estandarización o normalización de variables</li>
            <li>División en conjuntos de entrenamiento y prueba</li>
            <li>Visualizaciones interactivas y estadísticas descriptivas</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='border:1px solid #444444'>", unsafe_allow_html=True)

# ================= EJERCICIO 1: TITANIC =================
elif opcion == "Ejercicio 1: Titanic":
    st.header("Ejercicio 1: Dataset Titanic")
    st.markdown("Predicción de supervivencia de los pasajeros.")

    # Intentar cargar dataset desde URL
    titanic_url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

    try:
        df_titanic = pd.read_csv(titanic_url)
        st.success("Dataset cargado correctamente desde la web.")
    except Exception as e:
        st.error(f"No se pudo cargar el dataset desde la web: {e}")
        st.info("Intenta colocar el archivo 'titanic.csv' en la misma carpeta que este script.")
        # Intentar cargar desde archivo local
        try:
            df_titanic = pd.read_csv("titanic.csv")
            st.success("Dataset cargado correctamente desde archivo local.")
        except Exception as e_local:
            st.error(f"No se pudo cargar el archivo local: {e_local}")
            st.stop()  # Detiene la ejecución si no hay dataset

    st.subheader("Primeros registros originales")
    st.dataframe(df_titanic.head())

    # ---------------- PREPROCESAMIENTO ----------------
    st.subheader("Limpieza y preparación de datos")

    # Eliminar columnas irrelevantes
    df_titanic.drop(columns=["Name", "Ticket", "Cabin"], inplace=True)

    # Manejo de valores nulos
    df_titanic["Age"].fillna(df_titanic["Age"].mean(), inplace=True)
    df_titanic["Embarked"].fillna(df_titanic["Embarked"].mode()[0], inplace=True)

    # Codificación de variables categóricas
    df_titanic["Sex"] = LabelEncoder().fit_transform(df_titanic["Sex"])
    df_titanic["Embarked"] = LabelEncoder().fit_transform(df_titanic["Embarked"])

    # Estandarización de variables numéricas
    df_titanic[["Age", "Fare"]] = scaler.fit_transform(df_titanic[["Age", "Fare"]])

    st.success("Datos procesados correctamente.")

    # División de datos
    X = df_titanic.drop("Survived", axis=1)
    y = df_titanic["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # ---------------- SALIDAS ----------------
    st.subheader("Primeros 5 registros procesados")
    st.dataframe(pd.concat([X_train, y_train], axis=1).head())

    st.write("Shape de entrenamiento:", X_train.shape)
    st.write("Shape de prueba:", X_test.shape)
    st.markdown("---")

    # Opcional: mostrar un pequeño gráfico de supervivencia
    st.subheader("Distribución de supervivientes")
    fig, ax = plt.subplots()
    sns.countplot(x="Survived", data=df_titanic, palette="coolwarm", ax=ax)
    ax.set_xticklabels(["No sobrevivió", "Sobrevivió"])
    ax.set_ylabel("Cantidad de pasajeros")
    st.pyplot(fig)

# ================= EJERCICIO 2: STUDENT PERFORMANCE =================
elif opcion == "Ejercicio 2: Student Performance":
    st.header("Ejercicio 2: Dataset Student Performance")
    st.markdown("Predicción de la nota final (G3) de los estudiantes.")

    url = "https://raw.githubusercontent.com/arunk13/MSDA-Assignments/master/IS607Fall2015/Assignment3/student-mat.csv"

    # ---------------- CARGA DEL DATASET ----------------
    try:
        df_student = pd.read_csv(url, sep=";")
        df_student.columns = df_student.columns.str.strip()
        st.success("Dataset cargado correctamente desde la web.")
    except Exception as e:
        st.error(f"No se pudo cargar el dataset desde la web: {e}")
        st.stop()

    st.subheader("Primeros registros originales")
    st.dataframe(df_student.head())

    st.subheader("Limpieza y preparación de datos")
    df_student.drop_duplicates(inplace=True)

    # One Hot Encoding para variables categóricas
    categorical_cols = df_student.select_dtypes(include="object").columns.tolist()
    df_student = pd.get_dummies(df_student, columns=categorical_cols, drop_first=True)

    # Normalización de variables numéricas
    num_cols = ["age", "absences", "G1", "G2"]
    df_student[num_cols] = scaler.fit_transform(df_student[num_cols])

    # División en X e y
    X = df_student.drop("G3", axis=1)
    y = df_student["G3"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    st.success("Datos procesados correctamente.")
    st.write("Shape de entrenamiento:", X_train.shape)
    st.write("Shape de prueba:", X_test.shape)

    # ---------------- CORRELACIÓN ----------------
    st.subheader("Correlación entre notas G1, G2 y G3")
    corr_df = df_student[["G1", "G2", "G3"]].corr()
    st.dataframe(corr_df)

    st.subheader("Mapa de calor de correlación")
    fig, ax = plt.subplots()
    sns.heatmap(corr_df, annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)
    st.markdown("---")


# ================= EJERCICIO 3: IRIS =================
elif opcion == "Ejercicio 3: Iris":
    st.header("Ejercicio 3: Dataset Iris")

    # Cargar dataset
    iris = load_iris()
    df_iris = pd.DataFrame(iris.data, columns=iris.feature_names)
    df_iris["target"] = iris.target

    st.subheader("Primeros registros")
    st.dataframe(df_iris.head())

    # Estandarización
    df_iris[df_iris.columns[:-1]] = scaler.fit_transform(df_iris[df_iris.columns[:-1]])

    # División de datos
    X = df_iris.drop("target", axis=1)
    y = df_iris["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    st.write("Shape de entrenamiento:", X_train.shape)
    st.write("Shape de prueba:", X_test.shape)

    # Gráfico de dispersión
    st.subheader("Gráfico de dispersión: Sepal length vs Petal length")
    fig, ax = plt.subplots()
    target_names = iris.target_names
    y_train_names = y_train.map(lambda x: target_names[x])
    sns.scatterplot(
        x=X_train["sepal length (cm)"],
        y=X_train["petal length (cm)"],
        hue=y_train_names,
        palette="Set1",
        ax=ax
    )
    ax.set_xlabel("Sepal Length (estandarizado)")
    ax.set_ylabel("Petal Length (estandarizado)")
    ax.set_title("Distribución de Sepal Length vs Petal Length por clase")
    st.pyplot(fig)

    # Estadísticas descriptivas
    st.subheader("Estadísticas descriptivas del dataset Iris estandarizado")
    st.dataframe(df_iris.describe())
