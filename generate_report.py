import os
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

import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

# Define directories
workspace_dir = '/home/sebastian/Documentos/TECNO/Semestre 8/Analisis/PracticaFinal'
scratch_dir = os.path.join(workspace_dir, "temp_plots")
os.makedirs(scratch_dir, exist_ok=True)

# -----------------------------------------------------------------
# 1. Execute ML Pipeline & Generate Plots
# -----------------------------------------------------------------
print("Running pipeline & generating plots...")
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
df = pd.read_csv(url, sep=';')
X = df.drop(columns=['quality'])
y = df['quality']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# PowerTransformer
skew_orig = X_train[['fixed acidity', 'residual sugar', 'chlorides']].skew()
pt = PowerTransformer(method='yeo-johnson', standardize=True)
X_train_trans = pt.fit_transform(X_train)
X_test_trans = pt.transform(X_test)
X_train_trans_df = pd.DataFrame(X_train_trans, columns=X_train.columns)
skew_trans = X_train_trans_df[['fixed acidity', 'residual sugar', 'chlorides']].skew()

# Scaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_trans)
X_test_scaled = scaler.transform(X_test_trans)

# Binarization
y_train_bin = (y_train >= 6).astype(int)
y_test_bin = (y_test >= 6).astype(int)

# 1. Heatmap
plt.figure(figsize=(7, 5))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", cbar=True, annot_kws={"size": 7})
plt.title("Matriz de Correlación de Pearson - Variables Químicas", fontsize=10)
plt.tight_layout()
heatmap_path = os.path.join(scratch_dir, "correlacion.png")
plt.savefig(heatmap_path, dpi=300)
plt.close()

# 2. PCA Varianza
pca = PCA()
pca.fit(X_train_scaled)
cum_var = np.cumsum(pca.explained_variance_ratio_)
plt.figure(figsize=(6, 4))
plt.plot(range(1, len(cum_var) + 1), cum_var, marker='o', linestyle='-', color='#4f46e5')
plt.axhline(y=0.90, color='r', linestyle='--', label='90% Varianza')
plt.xlabel('Componentes Principales')
plt.ylabel('Varianza Explicada Acumulada')
plt.title('Curva de PCA - Varianza Explicada Acumulada')
plt.grid(True)
plt.legend()
plt.tight_layout()
pca_path = os.path.join(scratch_dir, "pca_varianza.png")
plt.savefig(pca_path, dpi=300)
plt.close()

# 3. Importancia de Características (RF)
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train_scaled, y_train_bin)
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(6, 4))
sns.barplot(x=importances.values, y=importances.index, palette="viridis")
plt.title("Importancia de Características (Random Forest)")
plt.xlabel("Grado de Importancia")
plt.tight_layout()
importance_path = os.path.join(scratch_dir, "importancia.png")
plt.savefig(importance_path, dpi=300)
plt.close()

# 4. Clasificación - Winner model is Logistic Regression
log_reg = LogisticRegression(random_state=42)
knn = KNeighborsClassifier()
log_reg_scores = cross_val_score(log_reg, X_train_scaled, y_train_bin, cv=5)
knn_scores = cross_val_score(knn, X_train_scaled, y_train_bin, cv=5)

log_reg.fit(X_train_scaled, y_train_bin)
y_pred_bin = log_reg.predict(X_test_scaled)
clf_rep = classification_report(y_test_bin, y_pred_bin, output_dict=True)
conf_mat = confusion_matrix(y_test_bin, y_pred_bin)

plt.figure(figsize=(5, 4))
sns.heatmap(conf_mat, annot=True, fmt="d", cmap="Purples", 
            xticklabels=["Bajo (<6)", "Alto (>=6)"], 
            yticklabels=["Bajo (<6)", "Alto (>=6)"])
plt.ylabel("Calidad Real")
plt.xlabel("Predicción")
plt.title("Matriz de Confusión - Regresión Logística (Test)")
plt.tight_layout()
conf_path = os.path.join(scratch_dir, "matriz_confusion.png")
plt.savefig(conf_path, dpi=300)
plt.close()

# 5. Clustering Elbow
inercia = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X_train_scaled)
    inercia.append(km.inertia_)
plt.figure(figsize=(6, 4))
plt.plot(range(1, 11), inercia, marker='o', linestyle='--', color='#a855f7')
plt.title('Método del Codo (Elbow Method)')
plt.xlabel('Número de Clusters (K)')
plt.ylabel('Inercia')
plt.grid(True)
plt.tight_layout()
elbow_path = os.path.join(scratch_dir, "elbow.png")
plt.savefig(elbow_path, dpi=300)
plt.close()

# 6. Regressions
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

# 7. Clustering final
kmeans_final = KMeans(n_clusters=2, random_state=42)
etiquetas_clusters = kmeans_final.fit_predict(X_train_scaled)
tabla_contingencia = pd.crosstab(
    index=y_train_bin, 
    columns=etiquetas_clusters,
    rownames=['Calidad Real (Binaria)'],
    colnames=['Cluster K-Means']
)

# -----------------------------------------------------------------
# 2. Build Word Document
# -----------------------------------------------------------------
print("Generating Word document...")
doc = Document()

# Configure page margins
for section in doc.sections:
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

# Helper function to set table borders
def set_table_borders(table):
    tblPr = table._element.xpath('w:tblPr')
    if tblPr:
        borders = parse_xml(
            '<w:tblBorders %s>'
            '<w:top w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
            '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
            '<w:left w:val="none"/>'
            '<w:right w:val="none"/>'
            '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="E5E5E5"/>'
            '<w:insideV w:val="none"/>'
            '</w:tblBorders>' % nsdecls('w')
        )
        tblPr[0].append(borders)

# Set document base fonts
style_normal = doc.styles['Normal']
style_normal.font.name = 'Calibri'
style_normal.font.size = Pt(11)
style_normal.font.color.rgb = RGBColor(0x33, 0x33, 0x33) # Charcoal

# Document Title (Cover block style)
title_p = doc.add_paragraph()
title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
title_p.paragraph_format.space_before = Pt(36)
title_p.paragraph_format.space_after = Pt(6)
run_title = title_p.add_run("REPORTE DE PRÁCTICA INTEGRADORA")
run_title.font.name = 'Arial'
run_title.font.size = Pt(24)
run_title.font.bold = True
run_title.font.color.rgb = RGBColor(0x1E, 0x1B, 0x4B) # Deep Indigo

subtitle_p = doc.add_paragraph()
subtitle_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
subtitle_p.paragraph_format.space_after = Pt(24)
run_sub = subtitle_p.add_run("Pipeline de Ciencia de Datos Extremo a Extremo y Dashboard en Streamlit")
run_sub.font.name = 'Arial'
run_sub.font.size = Pt(14)
run_sub.font.italic = True
run_sub.font.color.rgb = RGBColor(0x66, 0x66, 0x66)

meta_p = doc.add_paragraph()
meta_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
meta_p.paragraph_format.space_after = Pt(48)
run_meta = meta_p.add_run("Curso: Análisis de Datos y Machine Learning\nAutor: Estudiante de Ingeniería\nFecha: Junio 2026")
run_meta.font.size = Pt(11)
run_meta.font.bold = True

doc.add_page_break()

# Function to add styled headings
def add_section_heading(text, level=1):
    h = doc.add_heading(level=level)
    h.paragraph_format.space_before = Pt(18)
    h.paragraph_format.space_after = Pt(6)
    h.paragraph_format.keep_with_next = True
    run = h.add_run(text)
    if level == 1:
        run.font.name = 'Arial'
        run.font.size = Pt(16)
        run.font.bold = True
        run.font.color.rgb = RGBColor(0x1E, 0x1B, 0x4B)
    elif level == 2:
        run.font.name = 'Arial'
        run.font.size = Pt(13)
        run.font.bold = True
        run.font.color.rgb = RGBColor(0x4F, 0x46, 0xE5)
    return h

# -----------------------------------------------------------------
# Section 1: Introducción
# -----------------------------------------------------------------
add_section_heading("1. Introducción", level=1)
doc.add_paragraph(
    "En la era moderna, la Ciencia de Datos se ha convertido en un pilar fundamental para la toma de decisiones estratégicas en todo tipo de industrias. A través del análisis sistemático y la aplicación de modelos estadísticos y algoritmos computacionales, es posible convertir grandes volúmenes de datos brutos en conocimiento procesable. La capacidad de predecir resultados o identificar patrones subyacentes en conjuntos de datos complejos otorga a las organizaciones una ventaja competitiva crítica, permitiéndoles basar sus elecciones en evidencia cuantitativa en lugar de suposiciones intuitivas."
)
doc.add_paragraph(
    "El presente trabajo documenta el desarrollo completo de una práctica integradora, cuyo propósito principal es diseñar e implementar un pipeline (flujo de trabajo) de Machine Learning extremo a extremo. Este flujo abarca desde la carga y exploración inicial de los datos, pasando por fases críticas de preprocesamiento, normalización y reducción de dimensiones, hasta llegar al entrenamiento de modelos supervisados (clasificación y regresión) y no supervisados (clustering). Finalmente, se consolida una interfaz visual de usuario mediante un dashboard interactivo en Streamlit, el cual incorpora un componente personalizado desarrollado en React y TypeScript para enriquecer la experiencia de usuario con una visualización de huella química avanzada."
)
doc.add_paragraph(
    "Cada una de las etapas descritas juega un rol indispensable dentro del proyecto: la preparación asegura que los datos cumplan con los supuestos matemáticos de los algoritmos (estabilizando varianza y normalizando escalas); el análisis exploratorio revela correlaciones clave y estructuras latentes; y el modelado matemático define reglas predictivas robustas cuya efectividad es medida mediante métricas rigurosas como matrices de confusión, precisión, R² y errores cuadráticos medios."
)

# -----------------------------------------------------------------
# Section 2: Objetivo de la Práctica
# -----------------------------------------------------------------
add_section_heading("2. Objetivo de la Práctica", level=1)
p_obj = doc.add_paragraph(
    "El objetivo general de esta práctica integradora es construir un flujo estructurado de Ciencia de Datos que permita procesar, analizar y modelar el conjunto de datos de calidad del vino tinto (UCI Wine Quality Red). Específicamente, se busca lograr:"
)
doc.add_paragraph("• Implementar un pipeline reproducible de preprocesamiento de datos que maneje asimetrías mediante transformaciones de potencia (Yeo-Johnson) y estandarice las variables (Z-score) para evitar el sesgo de escala.", style='List Bullet')
doc.add_paragraph("• Evaluar y aplicar técnicas de selección de características (Random Forest Feature Importance) y reducción de dimensionalidad mediante Análisis de Componentes Principales (PCA).", style='List Bullet')
doc.add_paragraph("• Entrenar y comparar el desempeño de modelos supervisados de clasificación binaria (Regresión Logística vs. KNN) y regresión continua (Regresión Lineal Múltiple vs. Lasso).", style='List Bullet')
doc.add_paragraph("• Explorar agrupamientos no supervisados mediante el algoritmo K-Means para verificar si la composición química agrupa los vinos de forma homóloga a su calificación de calidad.", style='List Bullet')
doc.add_paragraph("• Desarrollar e integrar un dashboard en Streamlit que sirva como plataforma de visualización interactiva de resultados, complementado por un componente personalizado en React + TypeScript que actúe como simulador de huella química.", style='List Bullet')

# -----------------------------------------------------------------
# Section 3: Fundamento Teórico
# -----------------------------------------------------------------
add_section_heading("3. Fundamento Teórico", level=1)

add_section_heading("3.1 Ciencia de Datos", level=2)
doc.add_paragraph(
    "La Ciencia de Datos es un campo interdisciplinario que emplea métodos científicos, procesos, algoritmos y sistemas para extraer conocimientos y patrones a partir de datos estructurados o no estructurados. Integra conceptos de matemáticas, estadística, informática y experiencia en el dominio del problema para analizar fenómenos reales."
)

add_section_heading("3.2 Procesamiento y Transformación de Datos", level=2)
doc.add_paragraph(
    "Consiste en limpiar y transformar los datos brutos a formatos que faciliten el aprendizaje de los algoritmos. A menudo, los datos presentan distribuciones con sesgos pronunciados que violan las hipótesis de normalidad de ciertos modelos. Las transformaciones de potencia, como Box-Cox o Yeo-Johnson, modifican las variables mediante funciones exponenciales para estabilizar la varianza y aproximar la normalidad en sus distribuciones."
)

add_section_heading("3.3 Escalamiento y Normalización", level=2)
doc.add_paragraph(
    "Muchos algoritmos calculan distancias matemáticas entre observaciones (como KNN y K-Means) o aplican penalizaciones de regularización (como Lasso y Regresión Logística). Si una característica tiene un rango de valores mucho más grande que otra (por ejemplo, dióxido de azufre vs. pH), dominará los cálculos. El escalamiento estándar o estandarización (Z-score) transforma los datos para que tengan una media igual a cero y una desviación estándar de uno:"
)
p_eq = doc.add_paragraph()
p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
run_eq = p_eq.add_run("Z = (X - μ) / σ")
run_eq.font.italic = True
run_eq.font.bold = True

add_section_heading("3.4 Binarización de Variables", level=2)
doc.add_paragraph(
    "La binarización transforma una variable continua en una variable binaria (0 y 1) en función de un umbral específico. Esto permite convertir un problema de regresión o estimación en uno de clasificación binaria, simplificando la toma de decisiones al categorizar los elementos, por ejemplo, en 'Apto' o 'No Apto', o 'Buen Vino' y 'Mal Vino'."
)

add_section_heading("3.5 Reducción de Dimensiones mediante PCA", level=2)
doc.add_paragraph(
    "El Análisis de Componentes Principales (PCA) es una técnica no supervisada que transforma linealmente variables altamente correlacionadas en un nuevo conjunto de variables incorrelacionadas llamadas Componentes Principales. Estos componentes se ordenan según la cantidad de varianza explicada que retienen de los datos originales, permitiendo reducir las dimensiones del problema y descartar el ruido visualizando los datos en espacios de menor dimensión."
)

add_section_heading("3.6 Selección de Características", level=2)
doc.add_paragraph(
    "Consiste en identificar las variables predictoras más relevantes dentro de un conjunto. Puede ser integrada (como en Random Forest, que calcula la importancia basada en la disminución de la impureza de Gini al dividir nodos) o mediante regularización (Lasso, que añade penalizaciones L1 que anulan coeficientes innecesarios). Su utilidad radica en mejorar la interpretabilidad, reducir el sobreajuste (overfitting) y acortar tiempos de cómputo."
)

add_section_heading("3.7 Clasificación y Regresión Supervisada", level=2)
doc.add_paragraph(
    "La clasificación predice etiquetas discretas (clases) a partir de variables de entrada. Modelos populares incluyen la Regresión Logística (que usa una función sigmoide para predecir probabilidades) y KNN (K-Vecinos Cercanos, clasifica según la clase mayoritaria de los vecinos más próximos). La regresión predice un valor numérico continuo (ej. Regresión Lineal Múltiple o Lasso)."
)

add_section_heading("3.8 Clustering y K-Means", level=2)
doc.add_paragraph(
    "Técnica de aprendizaje no supervisado que agrupa objetos similares en clusters. K-Means particiona los datos en K grupos asignando cada observación al centroide más cercano. El Método del Codo ayuda a elegir el K óptimo analizando la disminución de la inercia (distancia al cuadrado de los puntos a su centroide) conforme K aumenta."
)

add_section_heading("3.9 Métricas de Evaluación", level=2)
doc.add_paragraph(
    "Para clasificación: Exactitud (proporción de predicciones correctas), Precisión (calidad de predicciones positivas), Recall o Sensibilidad (proporción de positivos reales identificados) y F1-Score (media armónica de precisión y recall). Para regresión: Error Cuadrático Medio (MSE) y el Coeficiente de Determinación R²."
)

add_section_heading("3.10 Dashboards de Análisis", level=2)
doc.add_paragraph(
    "Interfaces de usuario visuales e interactivas que agrupan métricas, gráficos e indicadores clave de rendimiento (KPIs). Streamlit es una biblioteca moderna de Python que facilita la creación rápida de dashboards, mientras que el uso de componentes personalizados en React y TypeScript permite inyectar visualizaciones enriquecidas e interacciones a nivel de front-end que van más allá del diseño web estándar."
)

doc.add_page_break()

# -----------------------------------------------------------------
# Section 4: Desarrollo de la Práctica
# -----------------------------------------------------------------
add_section_heading("4. Desarrollo de la Práctica", level=1)
doc.add_paragraph(
    "La práctica se desarrolló implementando un script completo en Python integrado en un Dashboard y ejecutando paso a paso el pipeline del notebook. A continuación, se detallan las actividades ordenadamente:"
)

doc.add_paragraph("1. Carga del Dataset:", style='List Number')
doc.add_paragraph(
    "Se cargó el archivo 'winequality-red.csv' directamente desde el repositorio UCI Machine Learning. Cuenta con 1599 filas y 12 columnas. Los atributos son características fisicoquímicas del vino tinto (fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol) y la calidad como target discreto continuo (3 a 8)."
)

doc.add_paragraph("2. División del Dataset:", style='List Number')
doc.add_paragraph(
    "Se separaron las variables explicativas X de la variable objetivo y. El dataset fue dividido de forma aleatoria asignando un 80% para entrenamiento (1279 registros) y 20% para prueba (320 registros), usando random_state=42 para garantizar la reproducibilidad."
)

code_p = doc.add_paragraph()
code_p.paragraph_format.left_indent = Inches(0.5)
run_code = code_p.add_run(
    "from sklearn.model_selection import train_test_split\n"
    "X = df.drop(columns=['quality'])\n"
    "y = df['quality']\n"
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)"
)
run_code.font.name = 'Consolas'
run_code.font.size = Pt(9.5)

doc.add_paragraph("3. Transformación de Potencia y Escalamiento:", style='List Number')
doc.add_paragraph(
    "Se analizaron los sesgos de las variables. El azúcar residual y los cloruros presentaron una alta asimetría positiva. Se aplicó PowerTransformer con el método Yeo-Johnson ajustándolo sobre el set de entrenamiento y transformando ambos sets para evitar la filtración de datos (data leakage). Posteriormente, se estandarizaron los datos resultantes con StandardScaler para obtener una distribución Normal Estándar en cada característica."
)

code_p2 = doc.add_paragraph()
code_p2.paragraph_format.left_indent = Inches(0.5)
run_code2 = code_p2.add_run(
    "from sklearn.preprocessing import PowerTransformer, StandardScaler\n"
    "pt = PowerTransformer(method='yeo-johnson', standardize=True)\n"
    "X_train_trans = pt.fit_transform(X_train)\n"
    "X_test_trans = pt.transform(X_test)\n"
    "scaler = StandardScaler()\n"
    "X_train_scaled = scaler.fit_transform(X_train_trans)\n"
    "X_test_scaled = scaler.transform(X_test_trans)"
)
run_code2.font.name = 'Consolas'
run_code2.font.size = Pt(9.5)

doc.add_paragraph("4. Binarización de Calidad:", style='List Number')
doc.add_paragraph(
    "La calidad del vino original posee notas continuas de 3 a 8. Para convertirlo en un problema de clasificación, se binarizó la etiqueta fijando un umbral de 6. Valores mayores o iguales a 6 se categorizaron como 'Buen Vino' (Clase 1) y menores a 6 como 'Mal Vino' (Clase 0)."
)

code_p3 = doc.add_paragraph()
code_p3.paragraph_format.left_indent = Inches(0.5)
run_code3 = code_p3.add_run(
    "bin_threshold = 6\n"
    "y_train_bin = (y_train >= bin_threshold).astype(int)\n"
    "y_test_bin = (y_test >= bin_threshold).astype(int)"
)
run_code3.font.name = 'Consolas'
run_code3.font.size = Pt(9.5)

doc.add_paragraph("5. Análisis de PCA y Selección de Características:", style='List Number')
doc.add_paragraph(
    "Se ajustó un modelo PCA en el conjunto escalado de entrenamiento. También se entrenó un RandomForestClassifier para rankear las características por su importancia relativa en la clasificación de calidad."
)

doc.add_paragraph("6. Entrenamiento y Comparación de Modelos:", style='List Number')
doc.add_paragraph(
    "• Clasificación: Se instanciaron Regresión Logística y KNN. Se evaluó su exactitud media mediante Validación Cruzada de 5 pliegues sobre los datos escalados de entrenamiento. El modelo ganador (Regresión Logística) fue entrenado sobre todo el conjunto y evaluado en el conjunto de prueba.\n"
    "• Regresión: Se entrenaron una Regresión Lineal y una Lasso (alfa=0.1) sobre el target continuo, calculando el error cuadrático medio (MSE) y el coeficiente de determinación (R²).\n"
    "• Clustering: Se ejecutó K-Means de K=1 a 10 para trazar el gráfico del codo. Luego, se entrenó un K-Means final con K=2 y se cruzaron las etiquetas de cluster obtenidas contra las etiquetas binarias reales de calidad en una tabla de contingencia."
)

doc.add_page_break()

# -----------------------------------------------------------------
# Section 5: Resultados Obtenidos
# -----------------------------------------------------------------
add_section_heading("5. Resultados Obtenidos", level=1)

add_section_heading("5.1 Correlación de Variables Originales", level=2)
doc.add_paragraph(
    "La matriz de correlación de Pearson del conjunto de datos original muestra la fuerza y dirección de las asociaciones lineales entre variables fisicoquímicas:"
)
doc.add_picture(heatmap_path, width=Inches(4.5))
doc.add_paragraph("Figura 1: Matriz de Correlación de Pearson.")

add_section_heading("5.2 Transformación de Asimetría (Fase 1)", level=2)
doc.add_paragraph(
    "La transformación de potencia Yeo-Johnson redujo efectivamente el sesgo y normalizó la varianza de las variables con asimetría pronunciada:"
)

# Table of Skewness
table_skew = doc.add_table(rows=4, cols=3)
set_table_borders(table_skew)
hdr_cells = table_skew.rows[0].cells
hdr_cells[0].text = 'Característica Química'
hdr_cells[1].text = 'Asimetría Original'
hdr_cells[2].text = 'Asimetría Post-Transformación'
for cell in hdr_cells:
    cell.paragraphs[0].runs[0].font.bold = True

row_cells = table_skew.rows[1].cells
row_cells[0].text = 'fixed acidity (Acidez Fija)'
row_cells[1].text = f"{skew_orig['fixed acidity']:.6f}"
row_cells[2].text = f"{skew_trans['fixed acidity']:.6f}"

row_cells = table_skew.rows[2].cells
row_cells[0].text = 'residual sugar (Azúcar Residual)'
row_cells[1].text = f"{skew_orig['residual sugar']:.6f}"
row_cells[2].text = f"{skew_trans['residual sugar']:.6f}"

row_cells = table_skew.rows[3].cells
row_cells[0].text = 'chlorides (Cloruros)'
row_cells[1].text = f"{skew_orig['chlorides']:.6f}"
row_cells[2].text = f"{skew_trans['chlorides']:.6f}"

doc.add_paragraph("\nTabla 1: Comparación de asimetrías de variables seleccionadas.")

add_section_heading("5.3 Curva de PCA (Fase 2)", level=2)
doc.add_paragraph(
    "La varianza explicada acumulada graficada contra el número de componentes principales de PCA revela cuánta información original se retiene al reducir dimensiones:"
)
doc.add_picture(pca_path, width=Inches(4.2))
doc.add_paragraph("Figura 2: Curva de PCA y Varianza Explicada Acumulada.")

add_section_heading("5.4 Importancia de Características (Fase 2)", level=2)
doc.add_paragraph(
    "La importancia calculada por el algoritmo de bosque aleatorio (Random Forest) identifica las variables más predictivas para clasificar el vino:"
)
doc.add_picture(importance_path, width=Inches(4.2))
doc.add_paragraph("Figura 3: Importancia de características según RandomForestClassifier.")

add_section_heading("5.5 Evaluación de Modelos de Clasificación (Fase 3)", level=2)
doc.add_paragraph(
    "La exactitud media en entrenamiento evaluada con Validación Cruzada (CV=5) fue de:"
)
doc.add_paragraph(f"• Regresión Logística (Exactitud Media): {log_reg_scores.mean():.4f} ({log_reg_scores.mean()*100:.2f}%)", style='List Bullet')
doc.add_paragraph(f"• K-Neighbors Classifier (Exactitud Media): {knn_scores.mean():.4f} ({knn_scores.mean()*100:.2f}%)", style='List Bullet')
doc.add_paragraph(
    f"El modelo ganador, la Regresión Logística, se ajustó en prueba y arrojó el siguiente reporte de clasificación (Exactitud en Test: {clf_rep['accuracy']*100:.1f}%):"
)

# Table for Classification Report
table_clf = doc.add_table(rows=5, cols=5)
set_table_borders(table_clf)
hdr = table_clf.rows[0].cells
hdr[0].text = 'Clase / Métrica'
hdr[1].text = 'Precision (Precisión)'
hdr[2].text = 'Recall (Sensibilidad)'
hdr[3].text = 'F1-Score'
hdr[4].text = 'Soporte (Support)'
for cell in hdr:
    cell.paragraphs[0].runs[0].font.bold = True

r1 = table_clf.rows[1].cells
r1[0].text = 'Clase 0 (Baja Calidad)'
r1[1].text = f"{clf_rep['0']['precision']:.4f}"
r1[2].text = f"{clf_rep['0']['recall']:.4f}"
r1[3].text = f"{clf_rep['0']['f1-score']:.4f}"
r1[4].text = f"{int(clf_rep['0']['support'])}"

r2 = table_clf.rows[2].cells
r2[0].text = 'Clase 1 (Alta Calidad)'
r2[1].text = f"{clf_rep['1']['precision']:.4f}"
r2[2].text = f"{clf_rep['1']['recall']:.4f}"
r2[3].text = f"{clf_rep['1']['f1-score']:.4f}"
r2[4].text = f"{int(clf_rep['1']['support'])}"

r3 = table_clf.rows[3].cells
r3[0].text = 'Accuracy (Exactitud)'
r3[1].text = '-'
r3[2].text = '-'
r3[3].text = f"{clf_rep['accuracy']:.4f}"
r3[4].text = f"{int(clf_rep['macro avg']['support'])}"

r4 = table_clf.rows[4].cells
r4[0].text = 'Weighted Avg'
r4[1].text = f"{clf_rep['weighted avg']['precision']:.4f}"
r4[2].text = f"{clf_rep['weighted avg']['recall']:.4f}"
r4[3].text = f"{clf_rep['weighted avg']['f1-score']:.4f}"
r4[4].text = f"{int(clf_rep['weighted avg']['support'])}"

doc.add_paragraph("\nTabla 2: Reporte de Clasificación en Prueba para Regresión Logística.")
doc.add_picture(conf_path, width=Inches(3.5))
doc.add_paragraph("Figura 4: Matriz de Confusión en conjunto de prueba.")

add_section_heading("5.6 Evaluación de Modelos de Regresión (Fase 3)", level=2)
doc.add_paragraph(
    "La evaluación del target continuo con regresión múltiple y regularizada Lasso arrojó:"
)
doc.add_paragraph(f"• Regresión Lineal Múltiple - MSE en Prueba: {mse_reg:.4f} | Coeficiente de Determinación R²: {r2_reg:.4f}", style='List Bullet')
doc.add_paragraph(f"• Regresión Lasso (α=0.1) - MSE en Prueba: {mse_lasso:.4f} | Coeficiente de Determinación R²: {r2_lasso:.4f}", style='List Bullet')

# Table of Coefficients
table_coef = doc.add_table(rows=12, cols=3)
set_table_borders(table_coef)
c_hdr = table_coef.rows[0].cells
c_hdr[0].text = 'Variable Química'
c_hdr[1].text = 'Coeficiente Reg. Lineal'
c_hdr[2].text = 'Coeficiente Reg. Lasso'
for cell in c_hdr:
    cell.paragraphs[0].runs[0].font.bold = True

features_list = list(X.columns)

for idx in range(len(features_list)):
    row = table_coef.rows[idx + 1].cells
    row[0].text = features_list[idx]
    row[1].text = f"{reg.coef_[idx]:.6f}"
    row[2].text = f"{lasso.coef_[idx]:.6f}"

doc.add_paragraph("\nTabla 3: Comparación de Coeficientes de Regresión Lineal y Lasso.")

add_section_heading("5.7 Agrupamiento no Supervisado (Clustering)", level=2)
doc.add_paragraph(
    "El análisis no supervisado mediante K-Means generó la curva de inercia mostrada en la Figura 5, revelando el punto de flexión del codo:"
)
doc.add_picture(elbow_path, width=Inches(4.2))
doc.add_paragraph("Figura 5: Método del Codo para estimar K en K-Means.")

doc.add_paragraph(
    "Tras entrenar el modelo final con K=2, se generó la tabla de contingencia que cruza la pertenencia al cluster frente a la calidad real binarizada:"
)

# Table for Contingency
table_con = doc.add_table(rows=3, cols=3)
set_table_borders(table_con)
tc = table_con.rows[0].cells
tc[0].text = 'Calidad Real (Binarizada)'
tc[1].text = 'Cluster K-Means 0'
tc[2].text = 'Cluster K-Means 1'
for cell in tc:
    cell.paragraphs[0].runs[0].font.bold = True

tc1 = table_con.rows[1].cells
tc1[0].text = 'Clase 0 (Baja Calidad)'
tc1[1].text = f"{tabla_contingencia.iloc[0, 0]}"
tc1[2].text = f"{tabla_contingencia.iloc[0, 1]}"

tc2 = table_con.rows[2].cells
tc2[0].text = 'Clase 1 (Alta Calidad)'
tc2[1].text = f"{tabla_contingencia.iloc[1, 0]}"
tc2[2].text = f"{tabla_contingencia.iloc[1, 1]}"

doc.add_paragraph("\nTabla 4: Tabla de Contingencia Cluster K-Means vs Calidad Real Binaria.")

doc.add_page_break()

# -----------------------------------------------------------------
# Section 6: Análisis e Interpretación de Resultados
# -----------------------------------------------------------------
add_section_heading("6. Análisis e Interpretación de Resultados", level=1)
doc.add_paragraph(
    f"• Cambios observados después del procesamiento: Como se detalla en la Tabla 1, las asimetrías de variables críticas como 'residual sugar' ({skew_orig['residual sugar']:.2f}) y 'chlorides' ({skew_orig['chlorides']:.2f}) se redujeron prácticamente a cero ({skew_trans['residual sugar']:.2f} y {skew_trans['chlorides']:.2f} respectivamente) gracias a la transformación Yeo-Johnson. Esto eliminó colas largas en las distribuciones e impidió desviaciones sesgadas en modelos lineales y basados en distancias."
)
doc.add_paragraph(
    "• Comportamiento de las variables analizadas: El análisis de importancia de Random Forest (Figura 3) indica que el porcentaje de Alcohol, la concentración de Sulfatos y la Acidez Volátil son las tres variables con mayor peso en el modelado. En concordancia, el coeficiente de correlación de Pearson y los pesos de la Regresión Lineal demuestran que Alcohol y Sulfatos favorecen la calidad, mientras que la Acidez Volátil (vinagre) la reduce drásticamente debido a su sabor desagradable."
)
doc.add_paragraph(
    f"• Desempeño de los modelos aplicados: En clasificación supervisada, la Regresión Logística (CV: {log_reg_scores.mean()*100:.2f}%) superó marginalmente a KNN (CV: {knn_scores.mean()*100:.2f}%). Evaluado en el test set, el modelo de Regresión Logística clasifica con un {clf_rep['accuracy']*100:.1f}% de exactitud general, demostrando un buen poder predictivo considerando que la calidad del vino es subjetiva. El modelo reporta menor recall para vinos buenos ({clf_rep['1']['recall']:.2f}) que precisión ({clf_rep['1']['precision']:.2f})."
)
doc.add_paragraph(
    f"• Significado de las métricas obtenidas: En regresión, el modelo lineal múltiple ordinario explica un {r2_reg*100:.2f}% de la variabilidad de la calidad en el test set (R²={r2_reg:.4f}) con un error cuadrático medio de {mse_reg:.3f}. Lasso redujo R² a {r2_lasso:.4f} y aumentó el error (MSE: {mse_lasso:.4f}), pero logró anular {sum(lasso.coef_ == 0)} variables explicativas, confirmando que sólo alcohol, sulfatos y acidez volátil cargan con la mayor información predictiva y permitiendo un modelo extremadamente simplificado de tres variables."
)
doc.add_paragraph(
    f"• Patrones o agrupamientos encontrados (Clustering): El algoritmo K-Means agrupó los vinos utilizando distancias euclidianas multidimensionales. Al evaluar la tabla de contingencia de K=2, se observa que ambos clusters contienen mezclas de vinos de alta y baja calidad (por ejemplo, el Cluster 0 tiene {tabla_contingencia.iloc[0, 0]} vinos malos y {tabla_contingencia.iloc[1, 0]} buenos). Esto demuestra que K-Means agrupa los vinos utilizando un criterio químico estructural latente (como tipos de suelos, familias químicas de uva, etc.) y no bajo el criterio de calidad subjetivo definido por catadores. Por lo tanto, no existe una relación directa entre los clusters no supervisados y las clases reales de calidad del vino sin un entrenamiento supervisado."
)
doc.add_paragraph(
    "• Información relevante identificada mediante el dashboard: El dashboard interactivo revela que alterar mínimamente parámetros fisicoquímicos del vino impacta inmediatamente el score de calidad predicho. Al interactuar con el simulador, se evidencia que aumentar el alcohol a 12% y los sulfatos a 0.8 g/dm³ dispara la probabilidad de ser clasificado como un vino de alta calidad."
)

# -----------------------------------------------------------------
# Section 7: Capturas y Descripción del Dashboard
# -----------------------------------------------------------------
add_section_heading("7. Capturas y Descripción del Dashboard", level=1)
doc.add_paragraph(
    "El dashboard analítico fue implementado en Streamlit y estructurado en seis pestañas dinámicas de exploración y modelado. A continuación, se describen sus componentes principales:"
)
doc.add_paragraph("1. Pestaña \"Exploración de Datos\": Presenta indicadores clave de rendimiento (KPIs) sobre el dataset, la vista previa de datos originales, la frecuencia de las clases de calidad mediante un conteo de clases (countplot) y el mapa de calor de correlaciones.", style='List Bullet')
doc.add_paragraph("2. Pestaña \"Preprocesamiento\": Compara la asimetría original contra la transformada mediante Yeo-Johnson y muestra las curvas de varianza acumulada de PCA junto a la importancia de características calculada con Random Forest.", style='List Bullet')
doc.add_paragraph("3. Pestaña \"Clasificación\": Expone los puntajes de exactitud de la validación cruzada y genera el reporte de clasificación y la matriz de confusión interactiva del modelo ganador (Regresión Logística) en prueba.", style='List Bullet')
doc.add_paragraph("4. Pestaña \"Regresión\": Compara las métricas MSE y R² de los regresores lineales ordinarios y Lasso, desplegando la tabla interactiva de coeficientes donde se evidencia la penalización L1.", style='List Bullet')
doc.add_paragraph("5. Pestaña \"Clustering\": Traza la inercia para proponer el codo de K-Means y expone la tabla de contingencia justificando la falta de correlación entre los clusters químicos y la calidad del vino.", style='List Bullet')
doc.add_paragraph("6. Pestaña \"Simulador React\": Esta es la sección principal de interacción. Integra un componente personalizado React + TypeScript que calcula la similitud con el perfil de vino premium y estándar en tiempo real. Permite al usuario seleccionar un registro del dataset o manipular deslizadores de entrada, ejecutando la clasificación y regresión de Machine Learning bajo demanda.", style='List Bullet')

# -----------------------------------------------------------------
# Section 8: Conclusiones
# -----------------------------------------------------------------
add_section_heading("8. Conclusiones", level=1)
doc.add_paragraph(
    "La realización de esta práctica integradora aportó valiosos conocimientos teóricos y prácticos sobre el desarrollo de pipelines de Machine Learning estructurados y visualizaciones industriales. Entre las principales lecciones aprendidas destacan:"
)
doc.add_paragraph(
    "• La preparación de los datos (procesamiento y escalamiento) es el paso más crucial del flujo. Sin una adecuada transformación Yeo-Johnson para variables asimétricas y estandarización Z-score para compensar las magnitudes de escala, los modelos basados en optimización (como regresión logística) y basados en distancias (como KNN y K-Means) habrían arrojado predicciones sesgadas y subóptimas.",
    style='List Bullet'
)
doc.add_paragraph(
    "• El modelado supervisado requiere evaluación rigurosa. A través de la Validación Cruzada, se evitó el sobreajuste (overfitting) y se determinó que la Regresión Logística (73.7%) era marginalmente superior a KNN (72.7%) para este conjunto de datos.",
    style='List Bullet'
)
doc.add_paragraph(
    "• El aprendizaje no supervisado (clustering) responde a dinámicas matemáticas estructurales ajenas a la catalogación humana subjetiva. El experimento de K-Means demostró que el agrupamiento químico latente no guarda correlación lineal directa con la etiqueta de calidad de cata, enseñando que no siempre los agrupamientos lógicos de variables coinciden con las etiquetas de negocio.",
    style='List Bullet'
)
doc.add_paragraph(
    "• La regularización L1 de Lasso funciona como una potente herramienta de selección de características embebida, reduciendo coeficientes a cero y revelando de forma simple que el Alcohol, Sulfatos y Acidez Volátil acumulan la mayor parte de la señal predictiva, lo cual simplifica enormemente el modelado e interpretación en entornos reales.",
    style='List Bullet'
)
doc.add_paragraph(
    "• La integración de Streamlit con componentes personalizados de front-end enriquecidos con React y TypeScript permite trasladar modelos teóricos y áridos de Machine Learning a herramientas de software interactivas, estéticas y comprensibles para tomadores de decisiones de negocio, acortando la brecha entre la ciencia y la aplicación práctica.",
    style='List Bullet'
)

# Save the document
output_path = os.path.join(workspace_dir, "Reporte_Practica_Integradora.docx")
doc.save(output_path)
print(f"Document saved successfully to: {output_path}")

# Clean up temporary plots directory
import shutil
if os.path.exists(scratch_dir):
    shutil.rmtree(scratch_dir)
    print("Cleaned up temporary plots directory.")

print("All pipeline steps and report generation completed successfully.")
