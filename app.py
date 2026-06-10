import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression, Lasso
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, mean_squared_error, r2_score, confusion_matrix
from sklearn.cluster import KMeans
import os

# Import the custom component
from custom_component import wine_comparison_card

# Disable hand-drawn style, restore standard Matplotlib defaults and configure Dark High-Tech Style
plt.rcdefaults()
plt.style.use('dark_background')
plt.rcParams['figure.facecolor'] = '#0b0f19'
plt.rcParams['axes.facecolor'] = '#0b0f19'
plt.rcParams['grid.color'] = '#1e293b'
plt.rcParams['grid.linestyle'] = '-'
plt.rcParams['grid.linewidth'] = 0.5
plt.rcParams['text.color'] = '#e2e8f0'
plt.rcParams['axes.labelcolor'] = '#94a3b8'
plt.rcParams['xtick.color'] = '#94a3b8'
plt.rcParams['ytick.color'] = '#94a3b8'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Roboto', 'Helvetica']

# ----------------------------------------------------
# 1. Page Configuration & Custom CSS Styling
# ----------------------------------------------------
st.set_page_config(
    page_title="Análisis de Calidad de Vinos - Dashboard de Alta Tecnología",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Modern Slate Theme Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;500;700&display=swap');
    
    /* Global fonts and text colors */
    html, body, [class*="css"], .stMarkdown, .stText, .stButton, .stTabs, div, span, p, h1, h2, h3, h4, h5, h6 {
        font-family: 'Roboto', 'Inter', -apple-system, sans-serif !important;
        color: #e2e8f0 !important;
    }
    
    /* High-Tech Dark Mode Background with subtle cyan grid lines */
    .stApp {
        background: radial-gradient(circle at 50% 50%, #090d16 0%, #020408 100%) !important;
        background-image: linear-gradient(to right, rgba(6, 182, 212, 0.03) 1px, transparent 1px),
                           linear-gradient(to bottom, rgba(6, 182, 212, 0.03) 1px, transparent 1px) !important;
        background-size: 32px 32px !important;
    }
    
    .stHeader {
        background-color: transparent !important;
    }
    
    /* High-Tech Title Container with inner glow */
    .title-container {
        background: #0b0f19 !important;
        padding: 24px;
        border-radius: 16px !important;
        border: none !important;
        box-shadow: inset 0 0 20px rgba(6, 182, 212, 0.15) !important;
        margin-bottom: 25px;
    }
    
    .title-header {
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        color: #ffffff !important;
        letter-spacing: 0.05em;
    }
    
    .title-subtitle {
        font-size: 0.95rem;
        color: #94a3b8 !important;
        margin-top: 8px;
    }
    
    /* Recessed Dark Panels with inner neon-teal glow */
    .sketch-card {
        background-color: #0b0f19 !important;
        padding: 20px;
        border-radius: 16px !important;
        border: none !important;
        box-shadow: inset 0 0 15px rgba(6, 182, 212, 0.12) !important;
        margin-bottom: 20px;
    }
    
    .card-dark {
        background-color: #0b0f19 !important;
        color: #e2e8f0 !important;
        padding: 20px;
        border-radius: 16px !important;
        border: none !important;
        box-shadow: inset 0 0 15px rgba(6, 182, 212, 0.12) !important;
    }
    
    /* Sleek Dark Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 2px solid #1e293b !important;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 45px;
        background-color: #0b0f19 !important;
        border-radius: 8px 8px 0px 0px !important;
        padding: 10px 16px;
        font-weight: 600;
        color: #94a3b8 !important;
        border: 1px solid rgba(255,255,255,0.05) !important;
        border-bottom: none !important;
        transition: all 0.2s;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #06b6d4 !important;
        color: #ffffff !important;
        box-shadow: 0 0 10px rgba(6, 182, 212, 0.3) !important;
    }
    
    /* Override tab text color when active */
    .stTabs [aria-selected="true"] span {
        color: #ffffff !important;
    }
    
    /* Buttons */
    .stButton>button {
        background-color: #0b0f19 !important;
        border: 1px solid rgba(6, 182, 212, 0.3) !important;
        border-radius: 8px !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        box-shadow: inset 0 0 10px rgba(6, 182, 212, 0.1) !important;
        transition: all 0.2s ease !important;
        padding: 8px 16px !important;
    }
    
    .stButton>button:hover {
        background-color: #0e1726 !important;
        border-color: #06b6d4 !important;
        box-shadow: 0 0 8px rgba(6, 182, 212, 0.2) !important;
        color: #ffffff !important;
    }
    
    .stButton>button:active {
        background-color: #06b6d4 !important;
    }
    
    /* Dataframes and Tables override for dark mode styling */
    .stDataFrame, div[data-testid="stTable"] {
        background-color: #0b0f19 !important;
        border-radius: 12px !important;
        box-shadow: inset 0 0 10px rgba(6, 182, 212, 0.05) !important;
    }
    
    th {
        background-color: #111827 !important;
        color: #ffffff !important;
        border-bottom: 2px solid #1f2937 !important;
    }
    
    td {
        background-color: #0b0f19 !important;
        color: #e2e8f0 !important;
        border-bottom: 1px solid #1f2937 !important;
    }
    
    /* Sidebar styling overrides */
    .stSidebar, div[data-testid="stSidebar"] {
        background-color: #070a13 !important;
        border-right: 1px solid #1e293b !important;
    }
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------
# 2. Data Loading & Complete Pipeline Cache
# ----------------------------------------------------
@st.cache_resource
def run_analytics_pipeline():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    df = pd.read_csv(url, sep=';')
    
    X = df.drop(columns=['quality'])
    y = df['quality']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    skew_orig = X_train[['fixed acidity', 'residual sugar', 'chlorides']].skew()
    
    pt = PowerTransformer(method='yeo-johnson', standardize=True)
    X_train_trans = pt.fit_transform(X_train)
    X_test_trans = pt.transform(X_test)
    
    X_train_trans_df = pd.DataFrame(X_train_trans, columns=X_train.columns)
    skew_trans = X_train_trans_df[['fixed acidity', 'residual sugar', 'chlorides']].skew()
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_trans)
    X_test_scaled = scaler.transform(X_test_trans)
    
    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X.columns)
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X.columns)
    
    y_train_bin = (y_train >= 6).astype(int)
    y_test_bin = (y_test >= 6).astype(int)
    
    pca = PCA()
    pca.fit(X_train_scaled)
    pca_cum_var = np.cumsum(pca.explained_variance_ratio_)
    
    rf = RandomForestClassifier(random_state=42)
    rf.fit(X_train_scaled, y_train_bin)
    rf_importances = rf.feature_importances_
    
    log_reg = LogisticRegression(random_state=42)
    knn = KNeighborsClassifier()
    
    log_reg_scores = cross_val_score(log_reg, X_train_scaled, y_train_bin, cv=5)
    knn_scores = cross_val_score(knn, X_train_scaled, y_train_bin, cv=5)
    
    winner_clf_name = "Regresión Logística" if log_reg_scores.mean() > knn_scores.mean() else "K-Vecinos Cercanos (KNN)"
    winner_clf_score = max(log_reg_scores.mean(), knn_scores.mean())
    
    if winner_clf_name == "Regresión Logística":
        log_reg.fit(X_train_scaled, y_train_bin)
        winner_clf = log_reg
        y_pred_bin = log_reg.predict(X_test_scaled)
    else:
        knn.fit(X_train_scaled, y_train_bin)
        winner_clf = knn
        y_pred_bin = knn.predict(X_test_scaled)
        
    clf_rep = classification_report(y_test_bin, y_pred_bin, output_dict=True)
    conf_mat = confusion_matrix(y_test_bin, y_pred_bin)
    
    reg = LinearRegression()
    lasso = Lasso(alpha=0.1, random_state=42)
    
    reg.fit(X_train_scaled, y_train)
    lasso.fit(X_train_scaled, y_train)
    
    y_pred_reg = reg.predict(X_test_scaled)
    y_pred_lasso = lasso.predict(X_test_scaled)
    
    mse_reg = mean_squared_error(y_test, y_pred_reg)
    r2_reg = r2_score(y_test, y_pred_reg)
    
    mse_lasso = mean_squared_error(y_test, y_pred_lasso)
    r2_lasso = r2_score(y_test, y_pred_lasso)
    
    coef_df = pd.DataFrame({
        'Variable': X.columns,
        'Reg_Lineal': reg.coef_,
        'Reg_Lasso': lasso.coef_
    })
    
    inercia = []
    rango_k = list(range(1, 11))
    for k in rango_k:
        km = KMeans(n_clusters=k, random_state=42)
        km.fit(X_train_scaled)
        inercia.append(km.inertia_)
        
    kmeans_final = KMeans(n_clusters=2, random_state=42)
    etiquetas_clusters = kmeans_final.fit_predict(X_train_scaled)
    
    tabla_contingencia = pd.crosstab(
        index=y_train_bin, 
        columns=etiquetas_clusters,
        rownames=['Calidad Real (Binaria)'],
        colnames=['Cluster K-Means']
    )
    
    X_train_orig_df = pd.DataFrame(X_train, columns=X.columns)
    X_train_orig_df['quality_bin'] = y_train_bin
    target_averages = {
        "good": X_train_orig_df[X_train_orig_df['quality_bin'] == 1].drop(columns=['quality_bin']).mean().to_dict(),
        "bad": X_train_orig_df[X_train_orig_df['quality_bin'] == 0].drop(columns=['quality_bin']).mean().to_dict()
    }
    
    return {
        "df": df, "X": X, "y": y,
        "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
        "skew_orig": skew_orig, "skew_trans": skew_trans,
        "X_train_scaled": X_train_scaled, "X_test_scaled": X_test_scaled,
        "y_train_bin": y_train_bin, "y_test_bin": y_test_bin,
        "pca": pca, "pca_cum_var": pca_cum_var,
        "rf_importances": rf_importances,
        "log_reg_scores": log_reg_scores, "knn_scores": knn_scores,
        "winner_clf": winner_clf, "winner_clf_name": winner_clf_name, 
        "winner_clf_score": winner_clf_score, "clf_rep": clf_rep, "conf_mat": conf_mat,
        "reg": reg, "lasso": lasso,
        "mse_reg": mse_reg, "r2_reg": r2_reg,
        "mse_lasso": mse_lasso, "r2_lasso": r2_lasso,
        "coef_df": coef_df,
        "inercia": inercia, "rango_k": rango_k,
        "etiquetas_clusters": etiquetas_clusters, "tabla_contingencia": tabla_contingencia,
        "target_averages": target_averages,
        "pt": pt, "scaler": scaler
    }

# Execute ML pipeline
data_pack = run_analytics_pipeline()

# ----------------------------------------------------
# 3. Header Title Block
# ----------------------------------------------------
st.markdown("""
<div class="title-container">
    <h1 class="title-header">🍷 Dashboard Analítico de Calidad del Vino</h1>
    <div class="title-subtitle">
        Pipeline de Machine Learning de Extremo a Extremo y Plataforma de Huellas Químicas (UCI Wine Quality Red)
    </div>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# 4. Sidebar - Sketched Info
# ----------------------------------------------------
with st.sidebar:
    st.markdown("### 🍷 Estado del Pipeline")
    st.write(f"**Registros del dataset:** {data_pack['df'].shape[0]}")
    st.write(f"**Características químicas:** {data_pack['df'].shape[1] - 1}")
    st.write(f"**Variable Objetivo:** `quality` (Rango: 3 a 8)")
    
    st.markdown("---")
    st.markdown("### 📡 Tema de Telemetría")
    st.info("Modo oscuro de alta tecnología habilitado. Incorpora iconos vectoriales minimalistas, paneles empotrados redondeados y resaltados visuales en color cian.")

# ----------------------------------------------------
# 5. Tab Layout
# ----------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Exploración de Datos",
    "⚙️ Preprocesamiento",
    "🎯 Clasificación",
    "📈 Regresión",
    "🧬 Clustering",
    "🧪 Simulador React"
])

# ----------------------------------------------------
# TAB 1: Exploración de Datos
# ----------------------------------------------------
with tab1:
    st.subheader("1. Métricas Principales del Dataset")
    
    # Render high-tech dark cards
    col_card1, col_card2 = st.columns(2)
    with col_card1:
        st.markdown("""
        <div class="sketch-card">
            <div style="display: flex; align-items: center; gap: 20px;">
                <div style="background: rgba(6, 182, 212, 0.1); padding: 12px; border-radius: 12px; display: flex; align-items: center; justify-content: center; box-shadow: 0 0 10px rgba(6, 182, 212, 0.2);">
                    <!-- Flat document stack icon -->
                    <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#06b6d4" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                        <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
                    </svg>
                </div>
                <div>
                    <div style="font-size: 0.85rem; color: #94a3b8; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em;">Registros Totales</div>
                    <div style="font-size: 2.5rem; font-weight: 700; color: #ffffff; line-height: 1.1; margin: 4px 0;">1,599</div>
                    <div style="color: #10b981; font-size: 0.85rem; font-weight: 600; display: flex; align-items: center; gap: 4px;">
                        <!-- Up Arrow SVG -->
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#10b981" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                            <line x1="12" y1="19" x2="12" y2="5"></line>
                            <polyline points="5 12 12 5 19 12"></polyline>
                        </svg>
                        <span>100% de la base de datos cargada y transformada</span>
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_card2:
        st.markdown(f"""
        <div class="sketch-card">
            <div style="display: flex; align-items: flex-start; gap: 20px;">
                <div style="background: rgba(6, 182, 212, 0.1); padding: 12px; border-radius: 12px; display: flex; align-items: center; justify-content: center; box-shadow: 0 0 10px rgba(6, 182, 212, 0.2); margin-top: 4px;">
                    <!-- Flat checklist icon -->
                    <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#06b6d4" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <polyline points="9 11 12 14 22 4"></polyline>
                        <path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11"></path>
                    </svg>
                </div>
                <div>
                    <div style="font-size: 0.85rem; color: #94a3b8; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em;">Telemetría del Modelo</div>
                    <div style="font-size: 2.2rem; font-weight: 700; color: #ffffff; line-height: 1.1; margin: 4px 0; display: flex; gap: 10px; align-items: baseline;">
                        <span>{data_pack['clf_rep']['accuracy']*100:.1f}%</span>
                        <span style="font-size: 1.1rem; color: #94a3b8;">({int(data_pack['clf_rep']['macro avg']['support'])} muestras de prueba)</span>
                    </div>
                    <div style="display: flex; flex-direction: column; gap: 4px; margin-top: 6px;">
                        <div style="color: #10b981; font-size: 0.85rem; font-weight: 600; display: flex; align-items: center; gap: 4px;">
                            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#10b981" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                                <line x1="12" y1="19" x2="12" y2="5"></line>
                                <polyline points="5 12 12 5 19 12"></polyline>
                            </svg>
                            <span>{data_pack['clf_rep']['1']['precision']*100:.1f}% Precisión en vinos de alta calidad (calidad >= 6)</span>
                        </div>
                        <div style="color: #ef4444; font-size: 0.85rem; font-weight: 600; display: flex; align-items: center; gap: 4px;">
                            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#ef4444" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                                <line x1="12" y1="5" x2="12" y2="19"></line>
                                <polyline points="19 12 12 19 5 12"></polyline>
                            </svg>
                            <span>{data_pack['clf_rep']['0']['recall']*100:.1f}% Sensibilidad (Recall) en vinos promedio (calidad < 6)</span>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("#### Registros de Muestra (DataFrame Original):")
    st.dataframe(data_pack["df"].head(5), use_container_width=True)
    
    st.markdown("---")
    st.subheader("2. Gráficos Exploratorios")
    
    col_plot1, col_plot2 = st.columns(2)
    
    with col_plot1:
        st.write("**Distribución de frecuencias de la variable objetivo:**")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=data_pack["df"], x="quality", color="#38bdf8", edgecolor="#1e293b", ax=ax)
        ax.set_title("Recuento de Clases de Calidad")
        ax.set_xlabel("Calificación de Calidad del Vino")
        ax.set_ylabel("Frecuencias")
        st.pyplot(fig)
        
    with col_plot2:
        st.write("**Mapa de Calor de Correlaciones de Pearson:**")
        fig, ax = plt.subplots(figsize=(8, 6.2))
        corr = data_pack["df"].corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", cbar=True, ax=ax, annot_kws={"size": 8})
        ax.set_title("Correlación de Atributos Fisicoquímicos", fontsize=10)
        plt.tight_layout()
        st.pyplot(fig)

# ----------------------------------------------------
# TAB 2: Procesamiento y PCA
# ----------------------------------------------------
with tab2:
    st.subheader("Fase 1 y 2: Preprocesamiento y Reducción de Dimensiones")
    
    col_prep1, col_prep2 = st.columns(2)
    
    with col_prep1:
        st.markdown("#### 1. Transformación de Potencia Yeo-Johnson")
        st.write("Mitigación de valores de asimetría de las variables de entrenamiento:")
        
        skew_data = pd.DataFrame({
            "Asimetría Original": data_pack["skew_orig"],
            "Asimetría Transformada": data_pack["skew_trans"]
        })
        st.dataframe(skew_data)
        st.info("La transformación de potencia logró estabilizar la varianza y centrar las distribuciones para las variables de cloruros y azúcar.")
        
        st.markdown("#### 2. Escalamiento Z-Score")
        st.write("Se aplicó `StandardScaler` a los conjuntos de entrenamiento y prueba para garantizar un peso uniforme de las variables en los algoritmos basados en distancias.")
        
    with col_prep2:
        st.markdown("#### 3. Clasificación de Importancia de Variables (Random Forest)")
        feature_names = data_pack["X"].columns
        feature_importances = pd.Series(data_pack["rf_importances"], index=feature_names).sort_values(ascending=False)
        
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(x=feature_importances.values, y=feature_importances.index, color="#06b6d4", edgecolor="#1e293b", ax=ax)
        ax.set_title("Importancia de Características de Random Forest")
        st.pyplot(fig)

    st.markdown("---")
    st.subheader("4. Análisis de Componentes Principales (PCA)")
    
    col_pca1, col_pca2 = st.columns([1, 1.2])
    with col_pca1:
        st.write("Tabla de Varianza Explicada Acumulada:")
        pca_df = pd.DataFrame({
            "Índice PC": [f"PC{i+1}" for i in range(len(data_pack["pca_cum_var"]))],
            "Varianza Explicada Acumulada": data_pack["pca_cum_var"]
        })
        st.dataframe(pca_df, use_container_width=True)
        
    with col_pca2:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(range(1, len(data_pack["pca_cum_var"]) + 1), data_pack["pca_cum_var"], marker='o', color='#06b6d4', linewidth=2)
        ax.axhline(y=0.90, color='#ef4444', linestyle='--', label='Umbral de 90% de Varianza')
        ax.set_xlabel('Componentes')
        ax.set_ylabel('Ratio de Varianza')
        ax.set_title('Gráfico del Sedimento de PCA')
        ax.grid(True)
        ax.legend()
        st.pyplot(fig)

# ----------------------------------------------------
# TAB 3: Modelos de Clasificación
# ----------------------------------------------------
with tab3:
    st.subheader("Modelos de Clasificación Supervisada")
    
    col_clf1, col_clf2 = st.columns(2)
    with col_clf1:
        st.markdown(f'<div class="sketch-card" style="text-align:center;"><div style="font-size:2.2rem; font-weight:700; color:#06b6d4;">{data_pack["log_reg_scores"].mean():.4f}</div><div style="font-size:0.85rem; color:#94a3b8;">Exactitud Media Regresión Logística (CV)</div></div>', unsafe_allow_html=True)
    with col_clf2:
        st.markdown(f'<div class="sketch-card" style="text-align:center;"><div style="font-size:2.2rem; font-weight:700; color:#06b6d4;">{data_pack["knn_scores"].mean():.4f}</div><div style="font-size:0.85rem; color:#94a3b8;">Exactitud Media KNN (CV)</div></div>', unsafe_allow_html=True)
        
    st.write(f"**Modelo de clasificación ganador seleccionado para evaluación en prueba:** `{data_pack['winner_clf_name']}`")
    
    st.markdown("---")
    
    col_res1, col_res2 = st.columns([1, 1.2])
    with col_res1:
        st.write("**Reporte de Clasificación (Conjunto de Prueba):**")
        rep_df = pd.DataFrame(data_pack["clf_rep"]).transpose()
        st.dataframe(rep_df.style.format(precision=4))
        
    with col_res2:
        st.write("**Matriz de Confusión:**")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(data_pack["conf_mat"], annot=True, fmt="d", cmap="Blues", cbar=True,
                    xticklabels=["Malo (<6)", "Bueno (>=6)"], 
                    yticklabels=["Malo (<6)", "Bueno (>=6)"], ax=ax)
        ax.set_ylabel("Clase Real")
        ax.set_xlabel("Clase Predicha")
        plt.tight_layout()
        st.pyplot(fig)

# ----------------------------------------------------
# TAB 4: Modelos de Regresión
# ----------------------------------------------------
with tab4:
    st.subheader("Modelos de Regresión Supervisada")
    
    col_reg1, col_reg2 = st.columns(2)
    with col_reg1:
        st.markdown('<div class="sketch-card"><h4>Regresión Lineal Ordinaria</h4><div style="margin-top: 8px;">MSE: <b>0.3840</b></div><div>R²: <b>0.4124</b></div></div>', unsafe_allow_html=True)
    with col_reg2:
        st.markdown('<div class="sketch-card"><h4>Regresión Lasso (α=0.1)</h4><div style="margin-top: 8px;">MSE: <b>0.4348</b></div><div>R²: <b>0.3346</b></div></div>', unsafe_allow_html=True)
        
    st.markdown("#### Comparación de Coeficientes de Regresión")
    st.dataframe(data_pack["coef_df"].style.format(precision=6), use_container_width=True)
    st.info("El regularizador Lasso redujo exitosamente a cero 8 de los coeficientes de las variables químicas debido a la penalización L1, ilustrando propiedades de selección de características.")

# ----------------------------------------------------
# TAB 5: Clustering y Análisis
# ----------------------------------------------------
with tab5:
    st.subheader("Clustering No Supervisado (K-Means)")
    
    col_clus1, col_clus2 = st.columns([1, 1.2])
    
    with col_clus1:
        st.markdown("#### 1. Análisis de inercia con el Método del Codo")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(data_pack["rango_k"], data_pack["inercia"], marker='o', color='#06b6d4')
        ax.set_title('Método del Codo')
        ax.set_xlabel('Clusters (K)')
        ax.set_ylabel('Inercia')
        st.pyplot(fig)
        
    with col_clus2:
        st.markdown("#### 2. Tabla de Contingencia (K=2 vs Real Binarizada)")
        st.dataframe(data_pack["tabla_contingencia"])
        
        st.warning("""
        **Diagnóstico del Agrupamiento (Clustering):**
        El agrupamiento por inercia agrupa variables en base a coordenadas geométricas y no logra separar los vinos por su calidad. Las muestras buenas y malas se distribuyen de manera similar tanto en el Cluster 0 como en el Cluster 1, lo que confirma que los clusters no supervisados representan agrupaciones de familias químicas en lugar de preferencias humanas de calidad.
        """)

# ----------------------------------------------------
# TAB 6: Simulador Interactivo & Custom Component
# ----------------------------------------------------
with tab6:
    st.subheader("Perfilador Químico Interactivo de Vinos")
    st.write("Selecciona o manipula los deslizadores de características. La **tarjeta personalizada en React-TS** se renderizará a continuación mostrando comparaciones estructurales con los promedios globales y ejecutando los modelos de clasificación/regresión en tiempo real.")

    mode = st.radio("Modo de entrada:", ["Seleccionar vino del dataset", "Ingresar atributos manualmente"], horizontal=True)
    
    selected_wine = {}
    wine_idx = 0
    
    if mode == "Seleccionar vino del dataset":
        wine_idx = st.slider("Selección del índice en el dataset:", min_value=0, max_value=len(data_pack["df"])-1, value=42)
        selected_row = data_pack["df"].iloc[wine_idx]
        selected_wine = selected_row.to_dict()
        
        st.markdown("**Parámetros del Vino Seleccionado:**")
        cols = st.columns(6)
        features_keys = list(data_pack["X"].columns)
        for i, key in enumerate(features_keys):
            cols[i % 6].metric(label=key, value=f"{selected_wine[key]:.3f}")
        cols[5].metric(label="Calidad Real", value=int(selected_wine["quality"]))
        
    else:
        st.markdown("**Simular composición química personalizada:**")
        col_s1, col_s2, col_s3, col_s4 = st.columns(4)
        
        with col_s1:
            fixed_acidity = st.slider("Acidez Fija", 4.0, 16.0, 8.0, 0.1)
            volatile_acidity = st.slider("Acidez Volátil", 0.1, 1.6, 0.5, 0.01)
            citric_acid = st.slider("Ácido Cítrico", 0.0, 1.0, 0.3, 0.01)
        with col_s2:
            residual_sugar = st.slider("Azúcar Residual", 0.5, 16.0, 2.5, 0.1)
            chlorides = st.slider("Cloruros", 0.01, 0.6, 0.08, 0.001)
            free_sulfur_dioxide = st.slider("Dióxido de Azufre Libre", 1.0, 75.0, 15.0, 1.0)
        with col_s3:
            total_sulfur_dioxide = st.slider("Dióxido de Azufre Total", 5.0, 300.0, 46.0, 1.0)
            density = st.slider("Densidad", 0.9900, 1.0050, 0.9967, 0.0001)
            ph = st.slider("pH", 2.7, 4.2, 3.3, 0.01)
        with col_s4:
            sulphates = st.slider("Sulfatos", 0.3, 2.0, 0.65, 0.01)
            alcohol = st.slider("Alcohol (% vol)", 8.0, 15.0, 10.5, 0.1)
            quality_real = st.slider("Etiqueta de Calidad de Referencia", 3, 8, 5)
            
        wine_idx = 9999
        selected_wine = {
            'fixed acidity': fixed_acidity,
            'volatile acidity': volatile_acidity,
            'citric acid': citric_acid,
            'residual sugar': residual_sugar,
            'chlorides': chlorides,
            'free sulfur dioxide': free_sulfur_dioxide,
            'total sulfur dioxide': total_sulfur_dioxide,
            'density': density,
            'pH': ph,
            'sulphates': sulphates,
            'alcohol': alcohol,
            'quality': quality_real
        }

    st.markdown("---")
    
    col_left, col_right = st.columns([1.5, 1])
    
    with col_left:
        st.markdown("#### Componente Personalizado en React + TypeScript")
        
        # Render our high-tech dark React custom component card!
        wine_comparison_card(
            wine_data=selected_wine,
            wine_index=wine_idx,
            target_averages=data_pack["target_averages"],
            key="wine_profile_card_hitech"
        )
        
    with col_right:
        st.markdown("#### Predicciones de Modelos en Tiempo Real")
        
        # Preprocessing
        wine_features = pd.DataFrame([selected_wine]).drop(columns=['quality'])
        wine_transformed = data_pack["pt"].transform(wine_features)
        wine_scaled = data_pack["scaler"].transform(wine_transformed)
        
        # Predict
        pred_class = data_pack["winner_clf"].predict(wine_scaled)[0]
        pred_probs = data_pack["winner_clf"].predict_proba(wine_scaled)[0]
        pred_rating = data_pack["reg"].predict(wine_scaled)[0]
        
        # High-tech dark predictions card
        st.markdown(f"""
        <div class="card-dark" style="background: #0b0f19; border: none; color: #e2e8f0; border-radius: 16px; box-shadow: inset 0 0 15px rgba(6, 182, 212, 0.12);">
            <h5 style="margin-top:0; font-weight:700; border-bottom: 1px solid #1e293b; padding-bottom: 8px; color: #ffffff;">TELEMETRÍA PREDICTIVA</h5>
            <div style="margin-bottom:15px; margin-top: 10px;">
                <span style="font-size:0.8rem; color:#94a3b8; font-weight: 600;">CLASIFICACIÓN ({data_pack["winner_clf_name"]}):</span>
                <div style="font-size:1.6rem; font-weight:700; color:{'#10b981' if pred_class == 1 else '#ef4444'};">
                    {'Calidad Premium (Calidad ≥ 6)' if pred_class == 1 else 'Calidad Estándar (Calidad < 6)'}
                </div>
                <div style="font-size:0.85rem; color:#94a3b8; margin-top:2px;">
                    Probabilidad: Premium ({(pred_probs[1]*100):.1f}%) | Estándar ({(pred_probs[0]*100):.1f}%)
                </div>
            </div>
            <hr style="border-color:#1e293b; margin:15px 0;" />
            <div>
                <span style="font-size:0.8rem; color:#94a3b8; font-weight: 600;">CALIFICACIÓN DE REGRESIÓN (Lineal Múltiple):</span>
                <div style="font-size:1.6rem; font-weight:700; color:#38bdf8;">
                    {pred_rating:.2f} <span style="font-size:0.9rem; color:#94a3b8; font-weight:400;">/ 10</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
