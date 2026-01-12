# -*- coding: utf-8 -*-
"""
Módulo de Aprendizaje Incremental para Araña Detectora de Intención de Pago
Sistema de validación rápida y reentrenamiento automático con 3 categorías
"""

import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings

warnings.filterwarnings("ignore")


class SistemaAprendizajePago:
    """
    Sistema de aprendizaje incremental para clasificación de intención de pago
    - Bootstrap con seed de 35 casos
    - Validación de 9 casos balanceados (3+3+3)
    - Reentrenamiento automático cada 30 casos
    - Modo Monitor con alertas de hitos
    - Modo Asistido activable a 85% precisión
    """

    def __init__(self, ruta_base=None):
        import os

        # Usar ruta proporcionada o directorio del script
        if ruta_base is None:
            ruta_base = os.path.dirname(os.path.abspath(__file__))
        self.ruta_base = ruta_base
        self.db_path = os.path.join(ruta_base, "aprendizaje_pago.db")
        self.modelo_path = os.path.join(ruta_base, "modelo_pago.pkl")
        self.vectorizer_path = os.path.join(ruta_base, "vectorizer_pago.pkl")
        self.seed_path = os.path.join(ruta_base, "etiquetas_modelo_semantico.xlsx")

        # Mapeo de categorías
        self.mapeo_etiquetas = {"PAGARÁ": 2, "DUDOSO": 1, "NO PAGARÁ": 0}
        self.mapeo_inverso = {v: k for k, v in self.mapeo_etiquetas.items()}
        # ✨ NUEVO: Variables para Modo Asistido
        self.modo_asistido_activo = False
        self.umbral_modo_asistido = 0.83  # 83% precisión

        self._inicializar_base_datos()

    def _inicializar_base_datos(self):
        """Crea la base de datos SQLite si no existe"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Tabla de casos validados
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS casos_validados (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fecha TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                texto TEXT NOT NULL,
                prediccion_sistema INTEGER,
                etiqueta_usuario INTEGER,
                confianza REAL,
                fue_correcto BOOLEAN,
                uso_numero INTEGER,
                es_seed BOOLEAN DEFAULT 0
            )
        """
        )

        # Tabla de historial de modelos
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS historial_modelos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fecha TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                uso_numero INTEGER,
                casos_totales INTEGER,
                precision_estimada REAL,
                mejora_porcentual REAL,
                es_bootstrap BOOLEAN DEFAULT 0
            )
        """
        )

        # Tabla de configuración del modo asistido
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS config_modo_asistido (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                activado BOOLEAN DEFAULT 0,
                fecha_activacion TIMESTAMP,
                precision_activacion REAL,
                casos_en_activacion INTEGER
            )
        """
        )

        conn.commit()
        conn.close()

    def cargar_seed(self):
        """
        Carga el seed inicial de 35 casos etiquetados desde Excel
        Detecta automáticamente las columnas correctas

        Returns:
            DataFrame con columnas: texto, categoria, etiqueta_numerica
        """
        try:
            if not os.path.exists(self.seed_path):
                print(f"❌ Error: Archivo seed no encontrado: {self.seed_path}")
                return None

            # Leer el archivo Excel
            df = pd.read_excel(self.seed_path)

            print(f"📋 Columnas encontradas en seed: {list(df.columns)}")

            # Detectar columna de texto (buscar varios nombres posibles)
            columna_texto = None
            posibles_texto = [
                "texto",
                "TEXTO",
                "Texto",
                "GESCOMENTA",
                "comentario",
                "gestion",
            ]
            for col in df.columns:
                if col in posibles_texto or any(
                    p.lower() in col.lower() for p in posibles_texto
                ):
                    columna_texto = col
                    break

            # Detectar columna de categoría
            columna_categoria = None
            posibles_categoria = [
                "categoria",
                "CATEGORIA",
                "Categoria",
                "clasificacion",
                "CLASIFICACION",
                "etiqueta",
            ]
            for col in df.columns:
                if col in posibles_categoria or any(
                    p.lower() in col.lower() for p in posibles_categoria
                ):
                    columna_categoria = col
                    break

            # Si no se detectaron automáticamente, usar las primeras 2 columnas
            if columna_texto is None:
                columna_texto = df.columns[0]
                print(f"⚠️  Usando primera columna como texto: '{columna_texto}'")

            if columna_categoria is None:
                columna_categoria = (
                    df.columns[1] if len(df.columns) > 1 else df.columns[0]
                )
                print(
                    f"⚠️  Usando segunda columna como categoría: '{columna_categoria}'"
                )

            print(f"✅ Columna de texto: '{columna_texto}'")
            print(f"✅ Columna de categoría: '{columna_categoria}'")

            # Renombrar columnas para consistencia
            df_seed = pd.DataFrame(
                {"texto": df[columna_texto], "categoria": df[columna_categoria]}
            )

            # Mapear categorías a números
            df_seed["etiqueta_numerica"] = df_seed["categoria"].map(
                self.mapeo_etiquetas
            )

            # Validar que todas las categorías son válidas
            if df_seed["etiqueta_numerica"].isna().any():
                print("❌ Error: Categorías inválidas en el seed")
                print(f"📊 Categorías encontradas: {df_seed['categoria'].unique()}")
                print(f"✅ Categorías válidas: {list(self.mapeo_etiquetas.keys())}")

                # Mostrar mapeo sugerido
                print(
                    "\n💡 Sugerencia: Verifique que las categorías en el Excel sean exactamente:"
                )
                for cat in self.mapeo_etiquetas.keys():
                    print(f"   - {cat}")

                return None

            return df_seed

        except Exception as e:
            print(f"❌ Error al cargar seed: {e}")
            import traceback

            traceback.print_exc()
            return None

    def entrenar_modelo_inicial(self, df_seed):
        """
        Entrena el modelo inicial con el seed

        Args:
            df_seed: DataFrame con el seed

        Returns:
            True si el entrenamiento fue exitoso
        """
        try:
            # Preparar datos
            X_texto = df_seed["texto"].values
            y = df_seed["etiqueta_numerica"].values

            # Crear y entrenar vectorizador
            print("📄 Vectorizando textos del seed...")
            vectorizer = TfidfVectorizer(
                max_features=1000, ngram_range=(1, 2), min_df=1
            )
            X = vectorizer.fit_transform(X_texto)

            # Entrenar modelo
            print("🤖 Entrenando modelo inicial...")
            modelo = LogisticRegression(
                max_iter=1000,
                random_state=42,
                multi_class="multinomial",
                solver="lbfgs",
            )
            modelo.fit(X, y)

            # Evaluar
            y_pred = modelo.predict(X)
            precision = accuracy_score(y, y_pred)

            print(f"✅ Modelo entrenado")
            print(f"📊 Precisión en seed: {precision:.2%}")

            # Guardar modelo y vectorizador
            joblib.dump(modelo, self.modelo_path)
            joblib.dump(vectorizer, self.vectorizer_path)
            print(f"💾 Modelo guardado: {os.path.basename(self.modelo_path)}")
            print(f"💾 Vectorizador guardado: {os.path.basename(self.vectorizer_path)}")

            # Guardar casos del seed en la base de datos
            self._guardar_seed_en_db(df_seed, y_pred, precision)

            # Registrar en historial
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO historial_modelos 
                (uso_numero, casos_totales, precision_estimada, mejora_porcentual, es_bootstrap)
                VALUES (0, ?, ?, 0, 1)
            """,
                (len(df_seed), precision),
            )
            conn.commit()
            conn.close()

            return True

        except Exception as e:
            print(f"❌ Error al entrenar modelo: {e}")
            import traceback

            traceback.print_exc()
            return False

    def _guardar_seed_en_db(self, df_seed, y_pred, precision):
        """Guarda los casos del seed en la base de datos"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            for idx, row in df_seed.iterrows():
                pred = int(y_pred[idx])
                etiqueta = int(row["etiqueta_numerica"])
                fue_correcto = pred == etiqueta

                cursor.execute(
                    """
                    INSERT INTO casos_validados 
                    (texto, prediccion_sistema, etiqueta_usuario, confianza, fue_correcto, uso_numero, es_seed)
                    VALUES (?, ?, ?, ?, ?, 0, 1)
                """,
                    (row["texto"], pred, etiqueta, precision, fue_correcto),
                )

            conn.commit()
            conn.close()

        except Exception as e:
            print(f"⚠️  Error al guardar seed en DB: {e}")

    def ejecutar_bootstrap(self) -> bool:
        """
        Ejecuta el proceso de bootstrap automático con el seed inicial
        Carga 35 casos etiquetados y entrena el modelo inicial

        Returns:
            True si el bootstrap fue exitoso, False en caso contrario
        """
        try:
            print("🌱 PRIMERA EJECUCIÓN - BOOTSTRAP CON SEED")
            print("=" * 70)

            # Cargar seed
            print("📊 Cargando seed inicial de casos etiquetados...")
            df_seed = self.cargar_seed()

            if df_seed is None or len(df_seed) == 0:
                print("❌ Error: No se pudo cargar el seed")
                return False

            print(f"✅ Seed cargado: {len(df_seed)} casos")

            # Mostrar distribución
            conteo = df_seed["categoria"].value_counts()
            print("   📊 Distribución:")
            for cat, count in conteo.items():
                print(f"      • {cat}: {count} casos")

            # Entrenar modelo inicial
            print("\n🔄 Entrenando modelo inicial con seed...")
            if not self.entrenar_modelo_inicial(df_seed):
                print("❌ Error al entrenar modelo inicial")
                return False

            print("\n✅ BOOTSTRAP COMPLETADO EXITOSAMENTE")
            print("=" * 70)
            print("💾 Archivos creados:")
            print("   • modelo_pago.pkl")
            print("   • vectorizer_pago.pkl")
            print("   • aprendizaje_pago.db")
            print("=" * 70)

            return True

        except Exception as e:
            print(f"❌ Error en bootstrap: {e}")
            import traceback

            traceback.print_exc()
            return False

    def seleccionar_casos_para_validacion(self, df_procesado):
        """
        Selecciona casos balanceados según el modo:
        - Modo Normal: 9 casos (3+3+3)
        - Modo Asistido: 6 casos (2+2+2)
        """
        try:
            # ✨ NUEVO: Determinar cantidad según modo
            if self.modo_asistido_activo:
                casos_por_categoria = 2
            else:
                casos_por_categoria = 3

            casos_seleccionados = []

            # Para cada categoría, seleccionar N casos
            for categoria in ["PAGARÁ", "DUDOSO", "NO PAGARÁ"]:
                casos_cat = df_procesado[
                    df_procesado["Prediccion_Categoria"] == categoria
                ]

                if len(casos_cat) >= casos_por_categoria:
                    # Estrategia: 1 alta, 1 media, 1 baja confianza
                    alta = (
                        casos_cat[casos_cat["Confianza_Maxima"] > 0.7].sample(
                            n=min(
                                1, len(casos_cat[casos_cat["Confianza_Maxima"] > 0.7])
                            )
                        )
                        if len(casos_cat[casos_cat["Confianza_Maxima"] > 0.7]) > 0
                        else pd.DataFrame()
                    )

                    media = (
                        casos_cat[
                            (casos_cat["Confianza_Maxima"] >= 0.5)
                            & (casos_cat["Confianza_Maxima"] <= 0.7)
                        ].sample(
                            n=min(
                                1,
                                len(
                                    casos_cat[
                                        (casos_cat["Confianza_Maxima"] >= 0.5)
                                        & (casos_cat["Confianza_Maxima"] <= 0.7)
                                    ]
                                ),
                            )
                        )
                        if len(
                            casos_cat[
                                (casos_cat["Confianza_Maxima"] >= 0.5)
                                & (casos_cat["Confianza_Maxima"] <= 0.7)
                            ]
                        )
                        > 0
                        else pd.DataFrame()
                    )

                    baja = (
                        casos_cat[casos_cat["Confianza_Maxima"] < 0.5].sample(
                            n=min(
                                1, len(casos_cat[casos_cat["Confianza_Maxima"] < 0.5])
                            )
                        )
                        if len(casos_cat[casos_cat["Confianza_Maxima"] < 0.5]) > 0
                        else pd.DataFrame()
                    )

                    casos_categoria = pd.concat([alta, media, baja])

                    # Si no llegamos a 3, completar con aleatorios
                    if len(casos_categoria) < 3:
                        faltantes = 3 - len(casos_categoria)
                        adicionales = casos_cat.sample(n=min(faltantes, len(casos_cat)))
                        casos_categoria = pd.concat([casos_categoria, adicionales])
                else:
                    casos_categoria = casos_cat.sample(
                        n=min(casos_por_categoria, len(casos_cat))
                    )

                casos_seleccionados.append(casos_categoria)

            return casos_seleccionados

        except Exception as e:
            print(f"⚠️  Error al seleccionar casos: {e}")
            return [pd.DataFrame(), pd.DataFrame(), pd.DataFrame()]

    def mostrar_validacion_express(self, casos_por_categoria, columna_texto):
        """
        Muestra casos para validación rápida según modo activo
        """
        # ✨ NUEVO: Calcular total dinámicamente
        total_casos = sum(len(casos) for casos in casos_por_categoria if len(casos) > 0)

        print("\n" + "=" * 70)
        print("🎓 MÓDULO DE APRENDIZAJE INCREMENTAL")
        print("=" * 70)

        if self.modo_asistido_activo:
            print("✨ MODO ASISTIDO ACTIVO")
            print(f"⏱️  Validación rápida: ~{total_casos} minutos")
            print(f"🎯 {total_casos} casos para mantener precisión")
        else:
            print(f"⏱️  Validación rápida: ~3 minutos")
            print(f"🎯 {total_casos} casos para mejorar precisión")

        print("=" * 70)

        validaciones = []
        categorias = ["PAGARÁ", "DUDOSO", "NO PAGARÁ"]
        iconos = ["✅", "⚠️ ", "❌"]

        caso_numero = 1
        for idx_cat, (casos, categoria, icono) in enumerate(
            zip(casos_por_categoria, categorias, iconos)
        ):
            if len(casos) == 0:
                continue

            print(f"\n{icono} CASOS MARCADOS COMO '{categoria}' (3):")
            print("-" * 70)

            for i, (_, row) in enumerate(casos.iterrows(), 1):
                texto = str(row[columna_texto])[:150]
                conf = row["Confianza_Maxima"]

                print(f"\n[{caso_numero}/{total_casos}] 📝 Texto: '{texto}...'")
                print(
                    f"        Sistema dice: {icono} {categoria} (Confianza: {conf:.2f})"
                )

                while True:
                    respuesta = (
                        input("        ¿Correcto? (s/n/saltar): ").strip().lower()
                    )
                    if respuesta in ["s", "n", "saltar"]:
                        break
                    print("        ❌ Respuesta inválida. Use: s, n o saltar")

                if respuesta != "saltar":
                    # Determinar etiqueta correcta
                    if respuesta == "s":
                        etiqueta = self.mapeo_etiquetas[categoria]
                    else:
                        # Preguntar cuál es la correcta
                        print("        ¿Cuál es la categoría correcta?")
                        print("        1. PAGARÁ")
                        print("        2. DUDOSO")
                        print("        3. NO PAGARÁ")

                        while True:
                            cat_correcta = input(
                                "        Ingrese número (1-3): "
                            ).strip()
                            if cat_correcta in ["1", "2", "3"]:
                                break

                        cat_map = {"1": "PAGARÁ", "2": "DUDOSO", "3": "NO PAGARÁ"}
                        etiqueta = self.mapeo_etiquetas[cat_map[cat_correcta]]

                    prediccion = self.mapeo_etiquetas[categoria]

                    validaciones.append(
                        {
                            "texto": row[columna_texto],
                            "prediccion": prediccion,
                            "etiqueta_usuario": etiqueta,
                            "confianza": conf,
                            "fue_correcto": (prediccion == etiqueta),
                        }
                    )

                caso_numero += 1

        return validaciones

    def guardar_validaciones(self, validaciones):
        """Guarda las validaciones en la base de datos"""
        if not validaciones:
            return

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Obtener número de uso actual
        cursor.execute(
            "SELECT COALESCE(MAX(uso_numero), 0) + 1 FROM casos_validados WHERE es_seed = 0"
        )
        uso_numero = cursor.fetchone()[0]

        for val in validaciones:
            cursor.execute(
                """
                INSERT INTO casos_validados 
                (texto, prediccion_sistema, etiqueta_usuario, confianza, fue_correcto, uso_numero, es_seed)
                VALUES (?, ?, ?, ?, ?, ?, 0)
            """,
                (
                    val["texto"],
                    val["prediccion"],
                    val["etiqueta_usuario"],
                    val["confianza"],
                    val["fue_correcto"],
                    uso_numero,
                ),
            )

        conn.commit()
        conn.close()

    def contar_validaciones_totales(self):
        """Cuenta cuántos casos se han validado (sin contar seed)"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM casos_validados WHERE es_seed = 0")
        total = cursor.fetchone()[0]
        conn.close()
        return total

    def obtener_precision_actual(self):
        """Calcula la precisión basada en validaciones históricas"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM casos_validados WHERE fue_correcto = 1")
        correctos = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM casos_validados")
        total = cursor.fetchone()[0]
        conn.close()

        if total == 0:
            return 0.0

        return correctos / total

    def verificar_y_activar_modo_asistido(self):
        """
        Verifica si se debe activar el Modo Asistido
        Se activa automáticamente al alcanzar 85% de precisión

        Returns:
            bool: True si está activo el modo asistido
        """
        precision_actual = self.obtener_precision_actual()

        # Verificar si ya está registrado en BD
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT activado FROM config_modo_asistido ORDER BY id DESC LIMIT 1"
        )
        resultado = cursor.fetchone()

        # Si ya está activado en BD, activar en memoria
        if resultado and resultado[0] == 1:
            self.modo_asistido_activo = True
            conn.close()
            return True

        # Si alcanzó el umbral y no está activado, activarlo
        if (
            precision_actual >= self.umbral_modo_asistido
            and not self.modo_asistido_activo
        ):
            self.modo_asistido_activo = True

            # Registrar activación en BD
            total_casos = self.contar_validaciones_totales()
            cursor.execute(
                """
                INSERT INTO config_modo_asistido 
                (activado, fecha_activacion, precision_activacion, casos_en_activacion)
                VALUES (1, datetime('now'), ?, ?)
            """,
                (precision_actual, total_casos),
            )
            conn.commit()

            print("\n" + "=" * 70)
            print("🎉 ¡MODO ASISTIDO ACTIVADO AUTOMÁTICAMENTE!")
            print("=" * 70)
            print(f"   ✅ Precisión alcanzada: {precision_actual:.1%}")
            print(f"   📊 Casos validados: {total_casos}")
            print(f"   🎯 Beneficio: Validación reducida a 6 casos")
            print("=" * 70)

        conn.close()
        return self.modo_asistido_activo

    def reentrenar_modelo(self):
        """Reentrena el modelo con todos los casos validados"""
        print("\n" + "=" * 70)
        print("🔄 REENTRENAMIENTO DEL MODELO")
        print("=" * 70)

        try:
            # Cargar casos validados
            conn = sqlite3.connect(self.db_path)
            df_validados = pd.read_sql_query(
                "SELECT texto, etiqueta_usuario FROM casos_validados", conn
            )
            conn.close()

            if len(df_validados) < 30:
                print("⚠️  Se necesitan al menos 30 casos para reentrenar")
                return False

            print(f"📊 Casos disponibles: {len(df_validados)}")

            # Cargar modelo y vectorizador actuales
            vectorizer_actual = joblib.load(self.vectorizer_path)

            # Preparar datos
            X_texto = df_validados["texto"].values
            y = df_validados["etiqueta_usuario"].values

            # Vectorizar
            print("📄 Vectorizando textos...")
            X = vectorizer_actual.transform(X_texto)

            # Entrenar nuevo modelo
            print("🤖 Entrenando modelo mejorado...")
            modelo_nuevo = LogisticRegression(
                max_iter=1000,
                random_state=42,
                multi_class="multinomial",
                solver="lbfgs",
            )
            modelo_nuevo.fit(X, y)

            # Evaluar
            y_pred = modelo_nuevo.predict(X)
            precision = accuracy_score(y, y_pred)

            print(f"✅ Modelo entrenado")
            print(f"📊 Precisión en casos validados: {precision:.2%}")

            # Guardar nuevo modelo con backup
            backup_path = self.modelo_path.replace(".pkl", "_backup.pkl")
            if os.path.exists(self.modelo_path):
                os.replace(self.modelo_path, backup_path)

            joblib.dump(modelo_nuevo, self.modelo_path)

            # Guardar en historial
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(
                "SELECT COALESCE(MAX(uso_numero), 0) FROM casos_validados WHERE es_seed = 0"
            )
            uso_numero = cursor.fetchone()[0]

            cursor.execute(
                """
                INSERT INTO historial_modelos 
                (uso_numero, casos_totales, precision_estimada, mejora_porcentual, es_bootstrap)
                VALUES (?, ?, ?, 0, 0)
            """,
                (uso_numero, len(df_validados), precision),
            )

            conn.commit()
            conn.close()

            print("💾 Modelo actualizado y guardado")
            return True

        except Exception as e:
            print(f"❌ Error al reentrenar: {e}")
            return False

    def mostrar_progreso(self, validaciones_nuevas):
        """Muestra el progreso del aprendizaje con Modo Monitor"""
        total = self.contar_validaciones_totales()
        precision = self.obtener_precision_actual()

        print("\n" + "=" * 70)
        print("📊 PROGRESO DE APRENDIZAJE")
        print("=" * 70)
        print(f"   ✅ Casos validados hoy: {len(validaciones_nuevas)}")
        print(f"   📈 Total acumulado: {total} casos")
        print(f"   🎯 Precisión estimada: {precision:.1%}")

        # Próximo reentrenamiento
        casos_hasta_retrain = 30 - (total % 30)
        if casos_hasta_retrain == 30:
            casos_hasta_retrain = 0

        if casos_hasta_retrain > 0:
            print(f"   ⏳ Próximo reentrenamiento: En {casos_hasta_retrain} casos más")
        else:
            print(f"   🔄 ¡Reentrenamiento disponible!")

        # 🎓 MODO MONITOR - Hitos
        self._verificar_hitos(total, precision)

        print("=" * 70)

    def _verificar_hitos(self, total, precision):
        """Verifica y muestra hitos del Modo Monitor"""
        hitos = {
            50: "🎉 ¡Primer hito alcanzado!",
            100: "🚀 ¡100 casos validados!",
            200: "💪 ¡Modelo maduro alcanzado!",
        }

        if total in hitos:
            print(f"\n   {hitos[total]}")

        if precision >= 0.8333:
            print(f"\n   ⭐ ¡EXCELENTE! Precisión >83%")
            print(f"   💡 Modo Asistido disponible (reduce validación a 3-6 casos)")

        if precision >= 0.90:
            print(f"\n   🏆 ¡EXTRAORDINARIO! Precisión >90%")
            print(f"   🎯 Modelo de nivel production-ready")

    def ejecutar_aprendizaje(self, df_procesado, columna_texto):
        """Método principal que ejecuta todo el flujo de aprendizaje"""
        try:
            # ✨ NUEVO: Verificar y activar modo asistido si corresponde
            self.verificar_y_activar_modo_asistido()

            # Determinar cantidad de casos según modo
            casos_a_validar = 6 if self.modo_asistido_activo else 9
            modo_texto = (
                "MODO ASISTIDO" if self.modo_asistido_activo else "mejorar el sistema"
            )

            # Preguntar si quiere validar
            print("\n" + "=" * 70)
            respuesta = (
                input(f"🎓 ¿Validar {casos_a_validar} casos para {modo_texto}? (s/n): ")
                .strip()
                .lower()
            )

            if respuesta != "s":
                print("⏭️  Aprendizaje omitido")
                return

            # Seleccionar casos
            casos_por_categoria = self.seleccionar_casos_para_validacion(df_procesado)

            if all(len(casos) == 0 for casos in casos_por_categoria):
                print("⚠️  No hay suficientes casos para validación")
                return

            # Mostrar y recoger validaciones
            validaciones = self.mostrar_validacion_express(
                casos_por_categoria, columna_texto
            )

            if len(validaciones) == 0:
                print("⏭️  No se validó ningún caso")
                return

            # Guardar
            self.guardar_validaciones(validaciones)
            print(f"\n💾 {len(validaciones)} validaciones guardadas")

            # Mostrar progreso
            self.mostrar_progreso(validaciones)

            # Verificar si es momento de reentrenar
            total = self.contar_validaciones_totales()

            if total >= 30 and total % 30 == 0:
                respuesta_retrain = (
                    input("\n🔄 ¿Reentrenar modelo ahora? (s/n): ").strip().lower()
                )
                if respuesta_retrain == "s":
                    self.reentrenar_modelo()

        except Exception as e:
            print(f"❌ Error en módulo de aprendizaje: {e}")
