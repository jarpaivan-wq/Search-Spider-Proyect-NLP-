# -*- coding: utf-8 -*-
"""
Araña Detectora de Intención de Pago
Sistema de clasificación con IA para detectar probabilidad de pago
Categorías: PAGARÁ / DUDOSO / NO PAGARÁ
"""

import pandas as pd
import os
import re
import unicodedata
from datetime import datetime
import pathlib
import joblib
from typing import Optional, Tuple, List, Union, Dict, Any
import sys
import gc
import warnings
import numpy as np
from collections import Counter
from modulo_aprendizaje_pago import SistemaAprendizajePago

# Suprimir warnings
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

TOKEN_REGEX = re.compile(r"\b\w+\b")


# ============================================================================
# ANALIZADOR CONTEXTUAL PARA INTENCIÓN DE PAGO
# ============================================================================
class AnalizadorIntenciónPago:
    """
    Analizador semántico especializado en detectar intención de pago
    Basado en los patrones identificados en el seed inicial
    """

    def __init__(self):
        # Patrones de PAGARÁ (alta intención de pago)
        self.patrones_pagara = {
            "alta_intencion": [
                # Acciones concretas
                "autoriza",
                "confirma",
                "regulariza",
                "cancelar",
                "confirma pago",
                "regulariza hoy",
                "pagara",
                "abono",
                "paga el",
                "informa que paga",
                # Fechas específicas
                "hoy",
                "mañana",
                "esta semana",
                "el dia",
                # Compromiso
                "pagara la diferencia",
                "lo regulariza",
                "acepta llamada",
                "autoriza contacto",
            ],
            "media_intencion": [
                "coordinará",
                "verá",
                "intentará",
                "cuando pueda",
                "pronto",
            ],
        }

        # Patrones de DUDOSO (ambigüedad)
        self.patrones_dudoso = {
            "ambiguedad_temporal": [
                "no tiene fecha",
                "sin fecha",
                "no sabe cuando",
                "verá qué puede hacer",
                "no sabe si pagara",
            ],
            "intermediarios": [
                "quien dice",
                "dice tener",
                "se deja mensaje",
                "tercero",
                "hija",
                "familiar",
            ],
            "evasion": [
                "corta",
                "se le llame",
                "mañana llama",
                "no contesta",
                "no responde ahora",
            ],
        }

        # Patrones de NO PAGARÁ (imposibilidad/negativa)
        self.patrones_no_pagara = {
            "impedimentos": [
                "fallecido",
                "cesante",
                "esta cesante",
                "no puede",
                "no tiene para",
                "no tiene dinero",
            ],
            "actitud_negativa": [
                "molesto",
                "enojado",
                "no quiere",
                "reclama",
                "dice que ya informo",
            ],
            "desconexion": [
                "no responde",
                "tercero dice",
                "no se encuentra",
                "numero equivocado",
            ],
        }

        # Indicadores de urgencia financiera
        self.indicadores_urgencia = [
            "urgente",
            "inmediato",
            "ahora",
            "ya",
            "hoy",
            "cuanto antes",
            "lo antes posible",
        ]

        # Palabras de negación
        self.negaciones = {"no", "nunca", "jamas", "sin", "nada", "nadie", "ninguno"}

        # Intensificadores
        self.intensificadores = {
            "muy",
            "demasiado",
            "extremadamente",
            "super",
            "re",
            "ultra",
            "sumamente",
            "bastante",
        }

    def detectar_patron_con_contexto(self, texto, patron, ventana=3):
        """
        Busca un patrón considerando contexto de negaciones e intensificadores
        """
        texto_lower = texto.lower()
        patron_texto = patron if isinstance(patron, str) else " ".join(patron)

        if patron_texto not in texto_lower:
            return False, False, False

        idx = texto_lower.find(patron_texto)
        palabras_antes = texto_lower[:idx].split()[-ventana:]

        tiene_negacion = any(neg in palabras_antes for neg in self.negaciones)
        tiene_intensificador = any(
            intens in palabras_antes for intens in self.intensificadores
        )

        return True, tiene_negacion, tiene_intensificador

    def analizar_intencion_pago(self, texto):
        """
        Analiza el texto y retorna scores para cada categoría
        """
        if not isinstance(texto, str):
            texto = str(texto)

        scores = {"PAGARÁ": 0.0, "DUDOSO": 0.0, "NO PAGARÁ": 0.0}
        detalles = {"PAGARÁ": [], "DUDOSO": [], "NO PAGARÁ": []}

        # Analizar patrones de PAGARÁ
        for nivel, patrones in self.patrones_pagara.items():
            for patron in patrones:
                encontrado, negado, intensificado = self.detectar_patron_con_contexto(
                    texto, patron
                )

                if encontrado:
                    if negado:
                        # Negación reduce score de PAGARÁ
                        scores["PAGARÁ"] -= 0.3
                        detalles["PAGARÁ"].append(f"Negación: '{patron}'")
                    else:
                        base_score = 0.8 if nivel == "alta_intencion" else 0.5
                        if intensificado:
                            base_score *= 1.3
                        scores["PAGARÁ"] += base_score
                        detalles["PAGARÁ"].append(f"Detectado: '{patron}'")

        # Analizar patrones de DUDOSO
        for tipo, patrones in self.patrones_dudoso.items():
            for patron in patrones:
                encontrado, negado, intensificado = self.detectar_patron_con_contexto(
                    texto, patron
                )

                if encontrado:
                    if not negado:
                        base_score = 0.6
                        if intensificado:
                            base_score *= 1.2
                        scores["DUDOSO"] += base_score
                        detalles["DUDOSO"].append(f"Ambigüedad: '{patron}'")

        # Analizar patrones de NO PAGARÁ
        for tipo, patrones in self.patrones_no_pagara.items():
            for patron in patrones:
                encontrado, negado, intensificado = self.detectar_patron_con_contexto(
                    texto, patron
                )

                if encontrado:
                    if negado:
                        # Doble negación: "no está cesante" reduce score negativo
                        scores["NO PAGARÁ"] -= 0.3
                        detalles["NO PAGARÁ"].append(
                            f"Negación de impedimento: '{patron}'"
                        )
                    else:
                        base_score = 0.9
                        if intensificado:
                            base_score *= 1.2
                        scores["NO PAGARÁ"] += base_score
                        detalles["NO PAGARÁ"].append(f"Impedimento: '{patron}'")

        # Normalizar scores
        for categoria in scores:
            scores[categoria] = np.clip(scores[categoria], 0.0, 1.0)

        return scores, detalles

    def extraer_caracteristicas_contextuales(self, texto):
        """
        Extrae todas las características contextuales del texto
        """
        if not isinstance(texto, str):
            texto = str(texto)

        # Analizar intención de pago
        scores, detalles = self.analizar_intencion_pago(texto)

        # Métricas lingüísticas
        palabras = texto.lower().split()
        num_palabras = len(palabras)
        palabras_unicas = len(set(palabras))
        diversidad = palabras_unicas / num_palabras if num_palabras > 0 else 0
        longitud_promedio = np.mean([len(p) for p in palabras]) if palabras else 0

        # Urgencia
        urgencia_detectada = sum(
            1 for ind in self.indicadores_urgencia if ind in texto.lower()
        )

        return {
            "score_pagara": scores["PAGARÁ"],
            "score_dudoso": scores["DUDOSO"],
            "score_no_pagara": scores["NO PAGARÁ"],
            "detalles_pagara": detalles["PAGARÁ"],
            "detalles_dudoso": detalles["DUDOSO"],
            "detalles_no_pagara": detalles["NO PAGARÁ"],
            "num_palabras": num_palabras,
            "diversidad_lexica": diversidad,
            "complejidad_linguistica": longitud_promedio,
            "urgencia_detectada": urgencia_detectada,
            "longitud_texto": len(texto),
        }


# ============================================================================
# CLASE PRINCIPAL: ARAÑA DETECTORA DE PAGO
# ============================================================================
class ArañaDetectoraPago:
    """
    Sistema de clasificación de intención de pago con IA
    Categorías: PAGARÁ / DUDOSO / NO PAGARÁ
    """

    def __init__(self):
        self.modelo = None
        self.vectorizer = None
        self.df = None
        self.df_original = None
        self.ruta_base = os.path.dirname(os.path.abspath(__file__))

        # Mapeo de predicciones (0, 1, 2 → categorías)
        self.mapeo_prediccion = {2: "PAGARÁ", 1: "DUDOSO", 0: "NO PAGARÁ"}

        self.max_preview_chars = 50

        # Componentes especializados
        self.analizador_intencion = AnalizadorIntenciónPago()

        # Sistema de aprendizaje con seed
        seed_path = os.path.join(self.ruta_base, "etiquetas_modelo_semantico.xlsx")
        self.sistema_aprendizaje = SistemaAprendizajePago(self.ruta_base)

        # Métricas de sesión
        self.metricas_ia = {
            "casos_alta_confianza": 0,
            "casos_revision_humana": 0,
            "distribucion_predicciones": {},
        }

    def mostrar_banner(self):
        """Muestra banner de bienvenida"""
        print("=" * 80)
        print("💰 ARAÑA DETECTORA DE INTENCIÓN DE PAGO - SISTEMA INTELIGENTE 💰")
        print("=" * 80)
        print("🎯 Clasificación en 3 categorías:")
        print("   ✅ PAGARÁ - Alta probabilidad de pago")
        print("   ⚠️  DUDOSO - Intención ambigua")
        print("   ❌ NO PAGARÁ - Baja/Nula probabilidad de pago")
        print("=" * 80)
        print("🧠 Análisis semántico contextual especializado")
        print("📊 Sistema de aprendizaje incremental con Modo Monitor")
        print("🚀 Modo Asistido disponible al alcanzar 85% precisión")
        print("=" * 80)
        print()

    def eliminar_acentos(self, texto: Union[str, None]) -> str:
        """Elimina acentos de un texto"""
        if texto is None or pd.isna(texto):
            return ""

        if not isinstance(texto, str):
            texto = str(texto)

        try:
            texto_normalizado = unicodedata.normalize("NFD", texto)
            return "".join(
                c for c in texto_normalizado if unicodedata.category(c) != "Mn"
            )
        except Exception:
            return str(texto)

    def normalizar_texto(self, texto: Union[str, None]) -> List[str]:
        """Normaliza texto convirtiéndolo a tokens"""
        if texto is None or pd.isna(texto):
            return []

        try:
            if not isinstance(texto, str):
                texto = str(texto)
            texto = texto.lower()
            texto = self.eliminar_acentos(texto)
            return TOKEN_REGEX.findall(texto)
        except Exception:
            return []

    def limpiar_ruta_archivo(self, ruta: str) -> str:
        """Limpia y normaliza la ruta de archivo"""
        if not ruta or not isinstance(ruta, str):
            return ""

        ruta = ruta.strip()
        caracteres_especiales = r"^[&$#@!%^*+=<>|`~\[\]{}]+|[&$#@!%^*+=<>|`~\[\]{}]+$"
        ruta = re.sub(caracteres_especiales, "", ruta).strip()
        ruta = re.sub(r'^["\'\s]+|["\'\s]+$', "", ruta)
        ruta = re.sub(r"[/\\]{2,}", lambda m: "\\" if "\\" in m.group() else "/", ruta)
        ruta = os.path.normpath(ruta)

        if sys.platform.startswith("win"):
            if ruta.startswith("\\") and not ruta.startswith("\\\\"):
                ruta = ruta[1:]

        return ruta

    def validar_entrada_numero(
        self, prompt: str, min_val: int, max_val: int, permitir_cancelar: bool = False
    ) -> Optional[int]:
        """Valida entrada numérica"""
        intentos = 0
        max_intentos = 5

        while intentos < max_intentos:
            try:
                if permitir_cancelar:
                    entrada = input(f"{prompt} (o 'q' para cancelar): ").strip()
                    if entrada.lower() in ["q", "quit", "salir", "exit"]:
                        return None
                else:
                    entrada = input(f"{prompt}: ").strip()

                if not entrada:
                    print("❌ Error: Entrada vacía")
                    intentos += 1
                    continue

                if entrada.isdigit():
                    numero = int(entrada)
                    if min_val <= numero <= max_val:
                        return numero
                    else:
                        print(
                            f"❌ Error: Ingrese un número entre {min_val} y {max_val}"
                        )
                else:
                    print("❌ Error: Ingrese solo números")

                intentos += 1

            except (KeyboardInterrupt, EOFError):
                print("\n👋 Operación cancelada")
                return None
            except Exception as e:
                print(f"❌ Error inesperado: {e}")
                intentos += 1

        print(f"❌ Demasiados intentos fallidos ({max_intentos})")
        return None

    def validar_entrada_texto(
        self, prompt: str, opciones_validas: List[str], case_sensitive: bool = False
    ) -> Optional[str]:
        """Valida entrada de texto"""
        intentos = 0
        max_intentos = 5

        while intentos < max_intentos:
            try:
                entrada = input(f"{prompt}: ").strip()

                if not entrada:
                    print("❌ Error: Entrada vacía")
                    intentos += 1
                    continue

                if not case_sensitive:
                    entrada_lower = entrada.lower()
                    for opcion in opciones_validas:
                        if entrada_lower == opcion.lower():
                            return opcion
                else:
                    if entrada in opciones_validas:
                        return entrada

                print(f"❌ Error: Opciones válidas: {', '.join(opciones_validas)}")
                intentos += 1

            except (KeyboardInterrupt, EOFError):
                print("\n👋 Operación cancelada")
                return (
                    opciones_validas[1]
                    if len(opciones_validas) > 1
                    else opciones_validas[0]
                )
            except Exception as e:
                print(f"❌ Error inesperado: {e}")
                intentos += 1

        print(f"❌ Demasiados intentos fallidos ({max_intentos})")
        return opciones_validas[0]

    def cargar_modelo(self) -> bool:
        """
        Carga el modelo de IA y vectorizador
        Si no existe, ejecuta bootstrap automático con el seed

        Returns:
            True si la carga/creación fue exitosa, False en caso contrario
        """
        ruta_modelo = os.path.join(self.ruta_base, "modelo_pago.pkl")
        ruta_vectorizer = os.path.join(self.ruta_base, "vectorizer_pago.pkl")

        try:
            print("📄 Validando archivos del modelo...")

            # Si no existen los archivos, ejecutar bootstrap
            if not os.path.exists(ruta_modelo) or not os.path.exists(ruta_vectorizer):
                print("⚠️  Modelo no encontrado - Ejecutando bootstrap automático...")
                print("")

                # Ejecutar bootstrap del módulo de aprendizaje
                if self.sistema_aprendizaje.ejecutar_bootstrap():
                    print("\n✅ Bootstrap completado exitosamente")
                    print("📄 Cargando modelo recién creado...")

                    # Ahora sí cargar el modelo creado
                    self.modelo = joblib.load(ruta_modelo)
                    self.vectorizer = joblib.load(ruta_vectorizer)

                    if self.modelo is None or self.vectorizer is None:
                        raise ValueError("Error al cargar modelo después de bootstrap")

                    print("✅ Modelo listo para clasificar")
                    return True
                else:
                    print("❌ Error en bootstrap automático")
                    return False

            # Cargar modelo y vectorizador existentes
            print("📄 Cargando modelo de IA...")
            self.modelo = joblib.load(ruta_modelo)

            print("📄 Cargando vectorizador...")
            self.vectorizer = joblib.load(ruta_vectorizer)

            # Validar que se cargaron correctamente
            if self.modelo is None or self.vectorizer is None:
                raise ValueError("Error al cargar los componentes")

            print("✅ Modelo y vectorizador cargados correctamente")
            print(
                f"📊 Modelo: {os.path.basename(ruta_modelo)} ({os.path.getsize(ruta_modelo):,} bytes)"
            )
            print(
                f"📊 Vectorizador: {os.path.basename(ruta_vectorizer)} ({os.path.getsize(ruta_vectorizer):,} bytes)"
            )
            return True

        except FileNotFoundError as e:
            print(f"❌ Error: {e}")
            print(f"📍 Verifique archivos en: {self.ruta_base}")
            return False
        except Exception as e:
            print(f"❌ Error inesperado al cargar modelo: {e}")
            import traceback

            traceback.print_exc()
            return False

    # ============================================================================
    # PARTE 2: VALIDACIÓN Y CARGA DE ARCHIVOS + FILTRO DE CASOS PAGADOS
    # ============================================================================

    def validar_archivo_excel(self, archivo: str) -> bool:
        """
        Valida que el archivo Excel sea válido y accesible

        Args:
            archivo: Ruta del archivo a validar

        Returns:
            True si el archivo es válido, False en caso contrario
        """
        try:
            # Validar existencia
            if not os.path.isfile(archivo):
                return False

            # Validar extensión
            if not archivo.lower().endswith((".xls", ".xlsx")):
                return False

            # Validar tamaño
            tamaño = os.path.getsize(archivo)
            if tamaño == 0:
                print("❌ Error: El archivo está vacío")
                return False
            if tamaño > 500 * 1024 * 1024:  # 500MB límite
                print("❌ Error: El archivo es demasiado grande (máximo 500MB)")
                return False

            # Validar acceso de lectura
            with open(archivo, "rb") as f:
                f.read(1024)  # Leer primeros 1KB

            return True

        except PermissionError:
            print("❌ Error: Sin permisos para leer el archivo")
            return False
        except Exception as e:
            print(f"❌ Error al validar archivo: {e}")
            return False

    def seleccionar_archivo(self) -> Optional[str]:
        """
        Permite al usuario seleccionar un archivo Excel con validación mejorada

        Returns:
            Ruta del archivo seleccionado o None si se cancela
        """
        print("\n📂 SELECCIÓN DE ARCHIVO")
        print("-" * 30)

        intentos = 0
        max_intentos = 5

        while intentos < max_intentos:
            try:
                print("\n💡 Tip: Puede arrastrar y soltar el archivo aquí")
                print("💡 Tip: Archivos soportados: .xls, .xlsx (máximo 500MB)")

                archivo = input(
                    "📄 Ingrese la ruta completa del archivo Excel: "
                ).strip()

                if not archivo:
                    continuar = self.validar_entrada_texto(
                        "¿Desea intentar de nuevo? (s/n)", ["s", "n"]
                    )
                    if continuar == "n":
                        return None
                    intentos += 1
                    continue

                # Limpiar ruta
                archivo_original = archivo
                archivo = self.limpiar_ruta_archivo(archivo)

                if archivo != archivo_original:
                    print(f"📧 Ruta corregida: {archivo}")

                print(f"🔍 Validando archivo: {archivo}")

                # Validación completa
                if not self.validar_archivo_excel(archivo):
                    print("💡 Verifique que:")
                    print("   - La ruta sea correcta")
                    print("   - El archivo exista y sea un Excel válido")
                    print("   - Tenga permisos de lectura")

                    continuar = self.validar_entrada_texto(
                        "¿Desea intentar de nuevo? (s/n)", ["s", "n"]
                    )
                    if continuar == "n":
                        return None
                    intentos += 1
                    continue

                tamaño_mb = os.path.getsize(archivo) / (1024 * 1024)
                print(
                    f"✅ Archivo válido: {os.path.basename(archivo)} ({tamaño_mb:.1f} MB)"
                )
                return archivo

            except (KeyboardInterrupt, EOFError):
                print("\n👋 Operación cancelada")
                return None
            except Exception as e:
                print(f"❌ Error inesperado: {e}")
                intentos += 1

        print(f"❌ Demasiados intentos fallidos ({max_intentos})")
        return None

    def cargar_excel(self, archivo: str) -> bool:
        """
        Carga el archivo Excel con mejor manejo de errores

        Args:
            archivo: Ruta del archivo Excel

        Returns:
            True si la carga fue exitosa, False en caso contrario
        """
        try:
            print("\n📊 CARGANDO ARCHIVO EXCEL")
            print("-" * 30)
            print("📄 Leyendo metadatos del archivo...")

            # Determinar engine
            engine = "openpyxl" if archivo.lower().endswith(".xlsx") else "xlrd"

            try:
                excel = pd.ExcelFile(archivo, engine=engine)
            except Exception as e:
                print(f"❌ Error con engine {engine}: {e}")
                engine_alt = "xlrd" if engine == "openpyxl" else "openpyxl"
                print(f"📄 Intentando con engine alternativo: {engine_alt}")
                excel = pd.ExcelFile(archivo, engine=engine_alt)

            hojas = excel.sheet_names
            print(f"✅ Archivo abierto correctamente")
            print(f"📋 Hojas encontradas: {len(hojas)}")

            # Mostrar hojas disponibles
            print("\n📋 Hojas disponibles:")
            for idx, hoja in enumerate(hojas, start=1):
                try:
                    df_info = pd.read_excel(archivo, sheet_name=hoja, nrows=0)
                    cols = len(df_info.columns)
                    print(f"   {idx}. {hoja} ({cols} columnas)")
                except:
                    print(f"   {idx}. {hoja} (info no disponible)")

            # Seleccionar hoja
            while True:
                try:
                    print(f"\n🎯 Seleccione una hoja (1-{len(hojas)})")
                    entrada = input("   Puede ingresar el número o nombre: ").strip()

                    hoja_seleccionada = None

                    # Validar si es número
                    if entrada.isdigit():
                        numero = int(entrada)
                        if 1 <= numero <= len(hojas):
                            hoja_seleccionada = hojas[numero - 1]
                        else:
                            print(f"❌ Error: Ingrese un número entre 1 y {len(hojas)}")
                            continue

                    # Validar si es nombre
                    if hoja_seleccionada is None:
                        for hoja in hojas:
                            if entrada.lower() == hoja.lower():
                                hoja_seleccionada = hoja
                                break

                    if hoja_seleccionada is None:
                        print("❌ Error: Hoja no encontrada")
                        continue

                    break

                except (KeyboardInterrupt, EOFError):
                    print("\n👋 Operación cancelada")
                    return False

            # Cargar la hoja
            print(f"📄 Cargando hoja '{hoja_seleccionada}'...")

            try:
                self.df = pd.read_excel(
                    archivo,
                    sheet_name=hoja_seleccionada,
                    engine=engine,
                    keep_default_na=True,
                )

                self.df_original = self.df.copy()
                self.df = self.df.convert_dtypes()

            except MemoryError:
                print("❌ Error: Archivo demasiado grande para la memoria")
                return False
            except Exception as e:
                print(f"❌ Error al cargar la hoja: {e}")
                return False

            # Validar datos
            if self.df.empty:
                print("❌ Error: La hoja no contiene datos")
                return False

            filas, columnas = self.df.shape
            tamaño_mb = self.df.memory_usage(deep=True).sum() / (1024 * 1024)

            print(f"✅ Hoja cargada exitosamente")
            print(f"📊 Dimensiones: {filas:,} filas, {columnas} columnas")
            print(f"💾 Memoria utilizada: {tamaño_mb:.1f} MB")

            return True

        except Exception as e:
            print(f"❌ Error al cargar Excel: {e}")
            return False
        finally:
            try:
                if "excel" in locals():
                    excel.close()
            except:
                pass

    def seleccionar_columna_texto(self) -> Optional[str]:
        """
        Permite seleccionar la columna de texto para análisis

        Returns:
            Nombre de la columna seleccionada o None
        """
        try:
            print("\n🔍 SELECCIÓN DE COLUMNA DE TEXTO")
            print("-" * 38)
            print("🧠 Seleccione la columna con comentarios de gestión")

            if len(self.df.columns) == 0:
                print("❌ Error: No hay columnas disponibles")
                return None

            # Análisis inteligente
            print("\n🔍 Analizando columnas automáticamente...")
            columnas_analizadas = self._analizar_columnas_inteligente()

            print("\n📋 Columnas disponibles:")
            for idx, (col, info) in enumerate(columnas_analizadas.items(), start=1):
                indicador = info["indicador"]
                score = info["texto_score"]
                print(f"   {idx}. {indicador} {col}")
                print(f"      Score: {score:.2f} - {info['descripcion']}")
                print(f"      Ejemplo: {info['ejemplo']}")
                print()

            # Recomendación
            mejor_columna = max(
                columnas_analizadas.items(), key=lambda x: x[1]["texto_score"]
            )
            if mejor_columna[1]["texto_score"] > 0.7:
                print(
                    f"💡 Recomendación IA: '{mejor_columna[0]}' (Score: {mejor_columna[1]['texto_score']:.2f})"
                )
                print()

            # Selección
            while True:
                try:
                    entrada = input(
                        f"🎯 Seleccione columna (1-{len(self.df.columns)}) o nombre: "
                    ).strip()

                    columna_seleccionada = None

                    if entrada.isdigit():
                        numero = int(entrada)
                        if 1 <= numero <= len(self.df.columns):
                            columna_seleccionada = list(columnas_analizadas.keys())[
                                numero - 1
                            ]
                        else:
                            print(
                                f"❌ Error: Ingrese número entre 1 y {len(self.df.columns)}"
                            )
                            continue
                    else:
                        for col in columnas_analizadas.keys():
                            if entrada.lower() == col.lower():
                                columna_seleccionada = col
                                break

                    if columna_seleccionada is None:
                        print("❌ Error: Columna no encontrada")
                        continue

                    # Validación de contenido
                    serie_valida = self.df[columna_seleccionada].dropna().astype(str)
                    textos_no_vacios = serie_valida[serie_valida.str.strip() != ""]

                    print(f"✅ Columna seleccionada: '{columna_seleccionada}'")
                    print(f"📊 Registros con texto válido: {len(textos_no_vacios):,}")

                    if len(textos_no_vacios) == 0:
                        print("❌ La columna no contiene texto válido")
                        continuar = self.validar_entrada_texto(
                            "¿Seleccionar otra columna? (s/n)", ["s", "n"]
                        )
                        if continuar == "n":
                            return None
                        continue

                    return columna_seleccionada

                except (KeyboardInterrupt, EOFError):
                    print("\n👋 Operación cancelada")
                    return None

        except Exception as e:
            print(f"❌ Error al seleccionar columna: {e}")
            return None

    def _analizar_columnas_inteligente(self) -> Dict[str, Dict[str, Any]]:
        """
        Analiza automáticamente las columnas para detectar contenido textual

        Returns:
            Diccionario con análisis de cada columna
        """
        resultados = {}

        for col in self.df.columns:
            try:
                serie = self.df[col].dropna()

                if len(serie) == 0:
                    info = {
                        "texto_score": 0.0,
                        "indicador": "❌",
                        "descripcion": "Sin datos válidos",
                        "ejemplo": "N/A",
                    }
                else:
                    serie_str = serie.astype(str)

                    # Métricas
                    longitud_promedio = serie_str.str.len().mean()
                    tiene_espacios = serie_str.str.contains(" ", na=False).any()
                    variedad_palabras = len(set(" ".join(serie_str.head(100)).split()))
                    contiene_letras = serie_str.str.contains("[a-zA-Z]", na=False).any()

                    # Calcular score
                    score = 0.0
                    if contiene_letras:
                        score += 0.3
                    if longitud_promedio > 10:
                        score += 0.2
                    if tiene_espacios:
                        score += 0.2
                    if variedad_palabras > 20:
                        score += 0.3

                    # Determinar descripción
                    if score >= 0.8:
                        descripcion = "Excelente para análisis"
                        indicador = "🎯"
                    elif score >= 0.6:
                        descripcion = "Buena calidad textual"
                        indicador = "📝"
                    elif score >= 0.4:
                        descripcion = "Calidad moderada"
                        indicador = "📄"
                    else:
                        descripcion = "Baja calidad textual"
                        indicador = "📊"

                    # Ejemplo
                    muestra = serie.iloc[0] if len(serie) > 0 else "Sin datos"
                    if isinstance(muestra, str) and len(muestra) > 50:
                        muestra = muestra[:50] + "..."
                    elif not isinstance(muestra, str):
                        muestra = str(muestra)[:50]

                    info = {
                        "texto_score": min(score, 1.0),
                        "indicador": indicador,
                        "descripcion": descripcion,
                        "ejemplo": muestra,
                    }

                resultados[col] = info

            except Exception:
                resultados[col] = {
                    "texto_score": 0.0,
                    "indicador": "❌",
                    "descripcion": "Error al analizar",
                    "ejemplo": "N/A",
                }

        return resultados

    def aplicar_filtro_casos_pagados(self) -> bool:
        """
        🆕 NUEVA FUNCIONALIDAD
        Permite filtrar casos ya pagados antes del procesamiento

        Returns:
            True si el filtrado fue exitoso o se omitió, False si hay error
        """
        print("\n🔍 FILTRO DE CASOS YA PAGADOS")
        print("-" * 40)
        print("💡 Esta función permite excluir casos que ya fueron pagados")
        print("💡 Útil para evitar procesar casos ya resueltos")

        aplicar_filtro = self.validar_entrada_texto(
            "\n¿Desea excluir casos ya pagados? (s/n)", ["s", "n"]
        )

        if aplicar_filtro == "n":
            print("⏭️  Filtro omitido - Se procesarán todos los casos")
            return True

        # Mostrar columnas disponibles
        print("\n📋 Columnas disponibles para filtrar:")
        print("-" * 40)
        for idx, col in enumerate(self.df.columns, 1):
            tipo = str(self.df[col].dtype)
            no_nulos = self.df[col].notna().sum()
            print(f"   {idx}. {col} ({tipo}) - {no_nulos:,} valores no nulos")

        # Seleccionar columna de estado
        print("\n🎯 Seleccione la columna que indica el estado de pago")
        columna_idx = self.validar_entrada_numero(
            "Ingrese el número de columna", 1, len(self.df.columns)
        )

        if columna_idx is None:
            print("⏭️  Filtro cancelado")
            return True

        columna_estado = self.df.columns[columna_idx - 1]

        # Mostrar valores únicos
        valores_unicos = self.df[columna_estado].dropna().unique()

        if len(valores_unicos) == 0:
            print("❌ Error: La columna seleccionada no tiene valores válidos")
            return True

        print(f"\n📊 Valores únicos en '{columna_estado}':")
        print("-" * 40)
        for idx, valor in enumerate(valores_unicos, 1):
            count = (self.df[columna_estado] == valor).sum()
            porcentaje = (count / len(self.df)) * 100
            print(f"   {idx}. '{valor}': {count:,} casos ({porcentaje:.1f}%)")

        # Seleccionar valor que indica "pagado"
        print("\n🎯 Seleccione el valor que indica 'YA PAGADO'")
        valor_idx = self.validar_entrada_numero(
            "Ingrese el número", 1, len(valores_unicos)
        )

        if valor_idx is None:
            print("⏭️  Filtro cancelado")
            return True

        valor_pagado = valores_unicos[valor_idx - 1]

        # Confirmar antes de aplicar
        casos_a_filtrar = (self.df[columna_estado] == valor_pagado).sum()
        print(f"\n⚠️  Se excluirán {casos_a_filtrar:,} casos con valor '{valor_pagado}'")

        confirmar = self.validar_entrada_texto("¿Confirmar filtro? (s/n)", ["s", "n"])

        if confirmar == "n":
            print("⏭️  Filtro cancelado")
            return True

        # Aplicar filtro
        casos_antes = len(self.df)
        self.df = self.df[self.df[columna_estado] != valor_pagado].copy()
        casos_despues = len(self.df)
        casos_filtrados = casos_antes - casos_despues

        print(f"\n✅ FILTRO APLICADO EXITOSAMENTE:")
        print(f"   • Casos antes: {casos_antes:,}")
        print(f"   • Casos excluidos: {casos_filtrados:,}")
        print(f"   • Casos restantes: {casos_despues:,}")
        print(f"   • Reducción: {(casos_filtrados/casos_antes)*100:.1f}%")

        if casos_despues == 0:
            print("\n❌ ERROR: No quedaron casos para procesar")
            print("💡 Todos los casos ya fueron pagados")
            return False

        if casos_despues < 10:
            print(f"\n⚠️  ADVERTENCIA: Solo quedan {casos_despues} casos")
            continuar = self.validar_entrada_texto(
                "¿Desea continuar con tan pocos casos? (s/n)", ["s", "n"]
            )
            if continuar == "n":
                return False

        return True

    # ============================================================================
    # PARTE 3: PROCESAMIENTO CON IA, SALIDA, GUARDADO Y EJECUCIÓN
    # ============================================================================

    def procesar_con_ia_intencion_pago(self, columna_texto: str) -> bool:
        """
        Método principal que procesa textos con IA para detectar intención de pago
        Clasifica en 3 categorías: PAGARÁ / DUDOSO / NO PAGARÁ

        Args:
            columna_texto: Nombre de la columna con el texto a analizar

        Returns:
            True si el procesamiento fue exitoso, False en caso contrario
        """
        print("\n" + "=" * 80)
        print("🧠 PROCESAMIENTO CON IA - DETECCIÓN DE INTENCIÓN DE PAGO")
        print("=" * 80)
        print("🎯 Clasificación en 3 categorías:")
        print("   ✅ PAGARÁ - Alta probabilidad de pago")
        print("   ⚠️  DUDOSO - Intención ambigua")
        print("   ❌ NO PAGARÁ - Baja/Nula probabilidad de pago")
        print("=" * 80)

        try:
            # ================================================================
            # FASE 1: PREPARACIÓN DE DATOS
            # ================================================================
            print("\n📄 FASE 1: PREPARACIÓN DE DATOS")
            print("-" * 40)
            print(f"📋 Columna seleccionada: '{columna_texto}'")

            textos_serie = self.df[columna_texto].fillna("").astype(str)
            total_textos = len(textos_serie)

            if total_textos == 0:
                print("❌ Error: No hay textos para procesar")
                return False

            print(f"📊 Total de textos a procesar: {total_textos:,}")

            # Análisis preliminar
            textos_vacios = (textos_serie.str.strip() == "").sum()
            longitud_promedio = textos_serie.str.len().mean()

            if textos_vacios > 0:
                print(f"⚠️  Textos vacíos encontrados: {textos_vacios:,}")
            print(f"📏 Longitud promedio: {longitud_promedio:.1f} caracteres")

            # Estimación de tiempo
            if total_textos > 5000:
                tiempo_estimado = (total_textos / 1000) * 0.8
                print(f"⏱️  Tiempo estimado: ~{tiempo_estimado:.1f} segundos")

            # ================================================================
            # FASE 2: EXTRACCIÓN DE CARACTERÍSTICAS CONTEXTUALES
            # ================================================================
            print("\n🔍 FASE 2: ANÁLISIS SEMÁNTICO CONTEXTUAL")
            print("-" * 40)
            print("🧠 Extrayendo características especializadas...")

            caracteristicas_lista = []

            # Procesar en lotes
            batch_size = 1000
            for i in range(0, total_textos, batch_size):
                end_idx = min(i + batch_size, total_textos)
                batch_textos = textos_serie.iloc[i:end_idx]

                if total_textos > 5000 and (i // batch_size) % 5 == 0:
                    progreso = (i / total_textos) * 100
                    print(f"   📊 Progreso: {progreso:.1f}% ({i:,}/{total_textos:,})")

                # Extraer características
                for texto in batch_textos:
                    carac = (
                        self.analizador_intencion.extraer_caracteristicas_contextuales(
                            texto
                        )
                    )
                    caracteristicas_lista.append(carac)

            # Convertir a DataFrame
            df_caracteristicas = pd.DataFrame(
                [
                    {
                        k: v
                        for k, v in c.items()
                        if k
                        not in [
                            "detalles_pagara",
                            "detalles_dudoso",
                            "detalles_no_pagara",
                        ]
                    }
                    for c in caracteristicas_lista
                ]
            )

            print("✅ Características extraídas")
            print(f"📊 ESTADÍSTICAS:")
            print(
                f"   • Score PAGARÁ promedio: {df_caracteristicas['score_pagara'].mean():.3f}"
            )
            print(
                f"   • Score DUDOSO promedio: {df_caracteristicas['score_dudoso'].mean():.3f}"
            )
            print(
                f"   • Score NO PAGARÁ promedio: {df_caracteristicas['score_no_pagara'].mean():.3f}"
            )

            # ================================================================
            # FASE 3: VECTORIZACIÓN Y PREDICCIÓN
            # ================================================================
            print("\n🤖 FASE 3: PREDICCIÓN CON MODELO DE IA")
            print("-" * 40)

            try:
                if total_textos > 50000:
                    print("📦 Procesando en lotes para optimizar memoria...")
                    batch_size = 10000
                    probabilidades_lista = []

                    for i in range(0, total_textos, batch_size):
                        end_idx = min(i + batch_size, total_textos)
                        batch_textos = textos_serie.iloc[i:end_idx]

                        progreso = ((i + batch_size) / total_textos) * 100
                        print(f"   📊 Lote: {min(progreso, 100):.1f}%")

                        batch_vec = self.vectorizer.transform(batch_textos)
                        batch_prob = self.modelo.predict_proba(batch_vec)
                        probabilidades_lista.extend(batch_prob)

                        del batch_vec
                        gc.collect()

                    probabilidades = np.array(probabilidades_lista)
                else:
                    print("📄 Vectorizando textos...")
                    textos_vec = self.vectorizer.transform(textos_serie)
                    print("🤖 Realizando predicciones...")
                    probabilidades = self.modelo.predict_proba(textos_vec)

            except MemoryError:
                print("❌ Error: Memoria insuficiente")
                return False

            print("✅ Predicciones generadas")

            # ================================================================
            # FASE 4: AGREGAR RESULTADOS AL DATAFRAME
            # ================================================================
            print("\n💾 FASE 4: INTEGRACIÓN DE RESULTADOS")
            print("-" * 40)

            predicciones = np.argmax(probabilidades, axis=1)
            predicciones_mapeadas = [
                self.mapeo_prediccion.get(pred, f"DESCONOCIDA_{pred}")
                for pred in predicciones
            ]

            # Columnas de predicción
            self.df["Prediccion_Categoria"] = predicciones_mapeadas
            self.df["Prediccion_Numerica"] = predicciones

            # Columnas de confianza
            self.df["Confianza_Maxima"] = np.max(probabilidades, axis=1)
            self.df["Prob_Pagara"] = probabilidades[:, 2]
            self.df["Prob_Dudoso"] = probabilidades[:, 1]
            self.df["Prob_NoPagara"] = probabilidades[:, 0]

            # Nivel de confianza basado en probabilidad máxima
            niveles_confianza = []
            for conf in self.df["Confianza_Maxima"]:
                if conf >= 0.7:
                    niveles_confianza.append("ALTA")
                elif conf >= 0.5:
                    niveles_confianza.append("MEDIA")
                else:
                    niveles_confianza.append("BAJA")

            self.df["Nivel_Confianza"] = niveles_confianza
            self.df["Requiere_Revision"] = self.df["Confianza_Maxima"] < 0.5

            # Características contextuales
            for col in df_caracteristicas.columns:
                self.df[f"Feature_{col}"] = df_caracteristicas[col]

            print("✅ Resultados integrados al DataFrame")

            # ================================================================
            # FASE 5: ESTADÍSTICAS Y RESUMEN
            # ================================================================
            print("\n" + "=" * 80)
            print("📊 RESULTADOS DEL ANÁLISIS")
            print("=" * 80)

            # Distribución de predicciones
            conteo_predicciones = pd.Series(predicciones_mapeadas).value_counts()
            print("\n🎯 DISTRIBUCIÓN DE PREDICCIONES:")
            for categoria in ["PAGARÁ", "DUDOSO", "NO PAGARÁ"]:
                cantidad = conteo_predicciones.get(categoria, 0)
                porcentaje = (cantidad / total_textos) * 100
                if categoria == "PAGARÁ":
                    icono = "✅"
                elif categoria == "DUDOSO":
                    icono = "⚠️ "
                else:
                    icono = "❌"
                print(f"   {icono} {categoria}: {cantidad:,} ({porcentaje:.1f}%)")

            # Distribución de confianza
            print(f"\n🎯 DISTRIBUCIÓN DE CONFIANZA:")
            confianza_dist = pd.Series(niveles_confianza).value_counts()
            for nivel in ["ALTA", "MEDIA", "BAJA"]:
                cantidad = confianza_dist.get(nivel, 0)
                porcentaje = (cantidad / total_textos) * 100
                if nivel == "ALTA":
                    icono = "🟢"
                elif nivel == "MEDIA":
                    icono = "🟡"
                else:
                    icono = "🔴"
                print(f"   {icono} {nivel}: {cantidad:,} ({porcentaje:.1f}%)")

            # Casos que requieren revisión
            casos_revision = self.df["Requiere_Revision"].sum()
            print(f"\n🔍 CASOS QUE REQUIEREN REVISIÓN MANUAL:")
            print(f"   • Total: {casos_revision:,}")
            print(f"   • Porcentaje: {(casos_revision/total_textos)*100:.1f}%")
            print(f"   • Criterio: Confianza < 50%")

            # Análisis por categoría
            pagara_count = conteo_predicciones.get("PAGARÁ", 0)
            if pagara_count > 0:
                print(f"\n✅ CASOS 'PAGARÁ':")
                print(f"   • Total: {pagara_count:,}")
                print(
                    f"   • Confianza promedio: {self.df[self.df['Prediccion_Categoria']=='PAGARÁ']['Confianza_Maxima'].mean():.3f}"
                )
                alta_conf = len(
                    self.df[
                        (self.df["Prediccion_Categoria"] == "PAGARÁ")
                        & (self.df["Nivel_Confianza"] == "ALTA")
                    ]
                )
                print(
                    f"   • Alta confianza: {alta_conf:,} ({(alta_conf/pagara_count)*100:.1f}%)"
                )

            print("\n" + "=" * 80)
            print("✅ PROCESAMIENTO COMPLETADO")
            print("=" * 80)

            gc.collect()
            return True

        except Exception as e:
            print(f"\n❌ Error durante el procesamiento: {e}")
            print("💡 Posibles causas:")
            print("   - Modelo incompatible con los datos")
            print("   - Memoria insuficiente")
            print("   - Datos corruptos")
            import traceback

            traceback.print_exc()
            return False

    def configurar_salida_avanzada(self) -> Tuple[pd.DataFrame, str]:
        """
        Configura la salida con opciones avanzadas de filtrado

        Returns:
            Tupla (DataFrame filtrado, mensaje descriptivo)
        """
        try:
            print("\n💾 CONFIGURACIÓN DE SALIDA")
            print("-" * 40)

            if len(self.df) == 0:
                print("Error: No hay datos para configurar")
                return pd.DataFrame(), "Sin datos"

            # Verificar columnas de IA
            columnas_ia = [
                "Prediccion_Categoria",
                "Confianza_Maxima",
                "Nivel_Confianza",
            ]
            if not all(col in self.df.columns for col in columnas_ia):
                print("Error: No se encontraron columnas de análisis de IA")
                return self.df.copy(), "Datos sin análisis"

            # Estadísticas
            total = len(self.df)
            pagara = len(self.df[self.df["Prediccion_Categoria"] == "PAGARÁ"])
            dudoso = len(self.df[self.df["Prediccion_Categoria"] == "DUDOSO"])
            no_pagara = len(self.df[self.df["Prediccion_Categoria"] == "NO PAGARÁ"])
            alta_conf = len(self.df[self.df["Nivel_Confianza"] == "ALTA"])
            revision = len(self.df[self.df["Requiere_Revision"] == True])

            print(f"📊 Estadísticas del análisis:")
            print(f"   • Total de registros: {total:,}")
            print(f"   • PAGARÁ: {pagara:,}")
            print(f"   • DUDOSO: {dudoso:,}")
            print(f"   • NO PAGARÁ: {no_pagara:,}")
            print(f"   • Alta confianza: {alta_conf:,}")
            print(f"   • Requieren revisión: {revision:,}")

            # Opciones de filtrado
            print(f"\n📋 Opciones de salida:")
            print("1. Todos los registros procesados")
            print("2. Solo casos 'PAGARÁ'")
            print("3. Solo casos 'DUDOSO'")
            print("4. Solo casos 'NO PAGARÁ'")
            print("5. Solo casos de alta confianza")
            print("6. Solo casos que requieren revisión")
            print("7. Personalizado por categoría y confianza")

            opcion = self.validar_entrada_numero("Seleccione una opción", 1, 7)
            if opcion is None:
                return self.df.copy(), "Configuración cancelada"

            mensaje = ""

            # Aplicar filtro
            if opcion == 1:
                df_a_guardar = self.df.copy()
                mensaje = f"Todos los registros: {len(df_a_guardar):,}"

            elif opcion == 2:
                df_a_guardar = self.df[
                    self.df["Prediccion_Categoria"] == "PAGARÁ"
                ].copy()
                mensaje = f"Solo casos PAGARÁ: {len(df_a_guardar):,}"

            elif opcion == 3:
                df_a_guardar = self.df[
                    self.df["Prediccion_Categoria"] == "DUDOSO"
                ].copy()
                mensaje = f"Solo casos DUDOSO: {len(df_a_guardar):,}"

            elif opcion == 4:
                df_a_guardar = self.df[
                    self.df["Prediccion_Categoria"] == "NO PAGARÁ"
                ].copy()
                mensaje = f"Solo casos NO PAGARÁ: {len(df_a_guardar):,}"

            elif opcion == 5:
                df_a_guardar = self.df[self.df["Nivel_Confianza"] == "ALTA"].copy()
                mensaje = f"Solo alta confianza: {len(df_a_guardar):,}"

            elif opcion == 6:
                df_a_guardar = self.df[self.df["Requiere_Revision"] == True].copy()
                mensaje = f"Solo requieren revisión: {len(df_a_guardar):,}"

            elif opcion == 7:
                # Filtrado personalizado
                print("\n🎯 FILTRADO PERSONALIZADO")
                print("-" * 40)
                print("Seleccione categoría:")
                print("1. PAGARÁ")
                print("2. DUDOSO")
                print("3. NO PAGARÁ")
                print("4. Todas")

                cat_opcion = self.validar_entrada_numero("Opción", 1, 4)

                if cat_opcion == 1:
                    df_filtrado = self.df[
                        self.df["Prediccion_Categoria"] == "PAGARÁ"
                    ].copy()
                elif cat_opcion == 2:
                    df_filtrado = self.df[
                        self.df["Prediccion_Categoria"] == "DUDOSO"
                    ].copy()
                elif cat_opcion == 3:
                    df_filtrado = self.df[
                        self.df["Prediccion_Categoria"] == "NO PAGARÁ"
                    ].copy()
                else:
                    df_filtrado = self.df.copy()

                print("\nSeleccione nivel de confianza:")
                print("1. ALTA")
                print("2. MEDIA")
                print("3. BAJA")
                print("4. Todos")

                conf_opcion = self.validar_entrada_numero("Opción", 1, 4)

                if conf_opcion == 1:
                    df_a_guardar = df_filtrado[
                        df_filtrado["Nivel_Confianza"] == "ALTA"
                    ].copy()
                elif conf_opcion == 2:
                    df_a_guardar = df_filtrado[
                        df_filtrado["Nivel_Confianza"] == "MEDIA"
                    ].copy()
                elif conf_opcion == 3:
                    df_a_guardar = df_filtrado[
                        df_filtrado["Nivel_Confianza"] == "BAJA"
                    ].copy()
                else:
                    df_a_guardar = df_filtrado.copy()

                mensaje = f"Filtrado personalizado: {len(df_a_guardar):,} casos"

            if len(df_a_guardar) == 0:
                print("\n⚠️  El filtro seleccionado no devolvió ningún caso")
                usar_todos = self.validar_entrada_texto(
                    "¿Usar todos los registros? (s/n)", ["s", "n"]
                )
                if usar_todos == "s":
                    df_a_guardar = self.df.copy()
                    mensaje = (
                        f"Todos los registros (filtro vacío): {len(df_a_guardar):,}"
                    )

            print(f"\n✅ Configuración: {mensaje}")

            # Opciones de columnas
            print("\n📋 ¿Qué columnas incluir?")
            print("1. Solo columnas principales (predicción + texto)")
            print("2. Principales + probabilidades")
            print("3. Todas las columnas incluyendo características")

            col_opcion = self.validar_entrada_numero("Seleccione", 1, 3)

            if col_opcion == 1:
                # Solo principales
                cols_principales = [
                    "Prediccion_Categoria",
                    "Confianza_Maxima",
                    "Nivel_Confianza",
                ]

                # Buscar columna de texto original
                for col in df_a_guardar.columns:
                    if (
                        col not in cols_principales
                        and df_a_guardar[col].dtype == "object"
                    ):
                        muestra = (
                            df_a_guardar[col].dropna().iloc[0]
                            if len(df_a_guardar[col].dropna()) > 0
                            else ""
                        )
                        if isinstance(muestra, str) and len(muestra) > 20:
                            cols_principales.insert(0, col)
                            break

                df_a_guardar = df_a_guardar[cols_principales]
                mensaje += f" - Solo columnas principales ({len(cols_principales)})"

            elif col_opcion == 2:
                # Principales + probabilidades
                cols_extendidas = []

                # Texto original
                for col in df_a_guardar.columns:
                    if df_a_guardar[col].dtype == "object":
                        muestra = (
                            df_a_guardar[col].dropna().iloc[0]
                            if len(df_a_guardar[col].dropna()) > 0
                            else ""
                        )
                        if isinstance(muestra, str) and len(muestra) > 20:
                            cols_extendidas.append(col)
                            break

                # Columnas de predicción y probabilidades
                cols_pred = [
                    "Prediccion_Categoria",
                    "Prediccion_Numerica",
                    "Confianza_Maxima",
                    "Prob_Pagara",
                    "Prob_Dudoso",
                    "Prob_NoPagara",
                    "Nivel_Confianza",
                    "Requiere_Revision",
                ]

                for col in cols_pred:
                    if col in df_a_guardar.columns:
                        cols_extendidas.append(col)

                df_a_guardar = df_a_guardar[cols_extendidas]
                mensaje += (
                    f" - Columnas principales + probabilidades ({len(cols_extendidas)})"
                )

            # opcion 3 mantiene todas las columnas

            return df_a_guardar, mensaje

        except Exception as e:
            print(f"Error al configurar salida: {e}")
            return self.df.copy(), f"Error: {e}"

    def guardar_resultados(
        self, df_a_guardar: pd.DataFrame, archivo_original: str
    ) -> bool:
        """
        Guarda los resultados en archivo Excel con formato profesional

        Args:
            df_a_guardar: DataFrame con los resultados
            archivo_original: Ruta del archivo original

        Returns:
            True si se guardó exitosamente, False en caso contrario
        """
        print("\n💾 GUARDADO DE RESULTADOS")
        print("-" * 35)

        try:
            if df_a_guardar is None or len(df_a_guardar) == 0:
                print("Error: No hay datos para guardar")
                return False

            tamaño_mb = df_a_guardar.memory_usage(deep=True).sum() / (1024 * 1024)
            print(
                f"📊 Datos a guardar: {len(df_a_guardar):,} registros ({tamaño_mb:.1f} MB)"
            )

            # Opción de guardado
            opcion_guardado = self.validar_entrada_texto(
                "¿Sobrescribir archivo original (o) o crear nuevo (n)?", ["o", "n"]
            )

            archivo_guardado = None

            if opcion_guardado == "n":
                # Crear archivo nuevo
                ruta_destino = (
                    input("Directorio destino (Enter para usar el mismo): ")
                    .strip()
                    .strip('"')
                    .strip("'")
                )

                if not ruta_destino:
                    ruta_destino = os.path.dirname(archivo_original)

                try:
                    ruta_destino_path = pathlib.Path(ruta_destino)
                    if not ruta_destino_path.exists():
                        print(f"Creando directorio: {ruta_destino}")
                        ruta_destino_path.mkdir(parents=True, exist_ok=True)
                except Exception as e:
                    print(f"Error con directorio: {e}")
                    ruta_destino = os.path.dirname(archivo_original)
                    ruta_destino_path = pathlib.Path(ruta_destino)

                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                nombre_base = pathlib.Path(archivo_original).stem
                nombre_archivo = f"{nombre_base}_IntPago_{timestamp}.xlsx"
                archivo_guardado = str(ruta_destino_path / nombre_archivo)

            else:
                # Backup del original
                try:
                    backup_name = archivo_original.replace(".xlsx", "_backup.xlsx")
                    backup_path = pathlib.Path(backup_name)

                    if backup_path.exists():
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        backup_path = backup_path.with_name(
                            f"{backup_path.stem}_{timestamp}{backup_path.suffix}"
                        )

                    import shutil

                    shutil.copy2(archivo_original, backup_path)
                    print(f"✅ Backup creado: {backup_path.name}")

                except Exception as e:
                    print(f"⚠️  No se pudo crear backup: {e}")
                    continuar = self.validar_entrada_texto(
                        "¿Continuar sin backup? (s/n)", ["s", "n"]
                    )
                    if continuar == "n":
                        return False

                archivo_guardado = archivo_original

            # Guardar con formato
            print("💾 Guardando archivo...")

            try:
                with pd.ExcelWriter(
                    archivo_guardado, engine="openpyxl", mode="w"
                ) as writer:
                    # Hoja principal
                    df_a_guardar.to_excel(
                        writer,
                        sheet_name="Resultados_IntPago",
                        index=False,
                        freeze_panes=(1, 0),
                    )

                    # Hoja de estadísticas
                    stats_data = {
                        "Métrica": [
                            "Total de registros",
                            "Casos PAGARÁ",
                            "Casos DUDOSO",
                            "Casos NO PAGARÁ",
                            "Confianza promedio",
                            "Alta confianza",
                            "Media confianza",
                            "Baja confianza",
                            "Requieren revisión",
                        ],
                        "Valor": [
                            len(df_a_guardar),
                            (
                                len(
                                    df_a_guardar[
                                        df_a_guardar["Prediccion_Categoria"] == "PAGARÁ"
                                    ]
                                )
                                if "Prediccion_Categoria" in df_a_guardar.columns
                                else 0
                            ),
                            (
                                len(
                                    df_a_guardar[
                                        df_a_guardar["Prediccion_Categoria"] == "DUDOSO"
                                    ]
                                )
                                if "Prediccion_Categoria" in df_a_guardar.columns
                                else 0
                            ),
                            (
                                len(
                                    df_a_guardar[
                                        df_a_guardar["Prediccion_Categoria"]
                                        == "NO PAGARÁ"
                                    ]
                                )
                                if "Prediccion_Categoria" in df_a_guardar.columns
                                else 0
                            ),
                            (
                                df_a_guardar["Confianza_Maxima"].mean()
                                if "Confianza_Maxima" in df_a_guardar.columns
                                else 0
                            ),
                            (
                                len(
                                    df_a_guardar[
                                        df_a_guardar["Nivel_Confianza"] == "ALTA"
                                    ]
                                )
                                if "Nivel_Confianza" in df_a_guardar.columns
                                else 0
                            ),
                            (
                                len(
                                    df_a_guardar[
                                        df_a_guardar["Nivel_Confianza"] == "MEDIA"
                                    ]
                                )
                                if "Nivel_Confianza" in df_a_guardar.columns
                                else 0
                            ),
                            (
                                len(
                                    df_a_guardar[
                                        df_a_guardar["Nivel_Confianza"] == "BAJA"
                                    ]
                                )
                                if "Nivel_Confianza" in df_a_guardar.columns
                                else 0
                            ),
                            (
                                len(
                                    df_a_guardar[
                                        df_a_guardar["Requiere_Revision"] == True
                                    ]
                                )
                                if "Requiere_Revision" in df_a_guardar.columns
                                else 0
                            ),
                        ],
                    }
                    df_stats = pd.DataFrame(stats_data)
                    df_stats.to_excel(writer, sheet_name="Estadisticas", index=False)

                    # Hoja de información del sistema
                    info_sistema = {
                        "Parámetro": [
                            "Fecha de Procesamiento",
                            "Versión del Sistema",
                            "Total Procesados",
                            "Archivo Original",
                            "Modelo Usado",
                        ],
                        "Valor": [
                            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "Araña Detectora Intención de Pago V1.0",
                            len(df_a_guardar),
                            os.path.basename(archivo_original),
                            "modelo_pago.pkl",
                        ],
                    }
                    df_info = pd.DataFrame(info_sistema)
                    df_info.to_excel(writer, sheet_name="Info_Sistema", index=False)

            except PermissionError:
                print("❌ Error: Archivo en uso o sin permisos")
                return False
            except Exception as e:
                print(f"❌ Error al guardar: {e}")
                return False

            # Verificar guardado
            if not os.path.exists(archivo_guardado):
                print("❌ Error: El archivo no se guardó")
                return False

            tamaño_archivo = os.path.getsize(archivo_guardado) / (1024 * 1024)

            print("✅ Archivo guardado exitosamente")
            print(f"📁 Ubicación: {archivo_guardado}")
            print(f"📊 Registros: {len(df_a_guardar):,}")
            print(f"💾 Tamaño: {tamaño_archivo:.2f} MB")
            print(f"\n📋 Hojas incluidas:")
            print(f"   • Resultados_IntPago (datos principales)")
            print(f"   • Estadisticas")
            print(f"   • Info_Sistema")

            return True

        except Exception as e:
            print(f"❌ Error crítico al guardar: {e}")
            return False

    def mostrar_resumen_final(self, df_procesado: pd.DataFrame):
        """
        Muestra resumen final con estadísticas y recomendaciones

        Args:
            df_procesado: DataFrame con los resultados procesados
        """
        print("\n" + "=" * 80)
        print("📊 RESUMEN FINAL - ARAÑA DETECTORA DE INTENCIÓN DE PAGO")
        print("=" * 80)

        if df_procesado is None or len(df_procesado) == 0:
            print("No se procesaron registros")
            return

        total = len(df_procesado)

        # Estadísticas de predicción
        if "Prediccion_Categoria" in df_procesado.columns:
            conteo = df_procesado["Prediccion_Categoria"].value_counts()
            pagara = conteo.get("PAGARÁ", 0)
            dudoso = conteo.get("DUDOSO", 0)
            no_pagara = conteo.get("NO PAGARÁ", 0)

            print(f"\n🎯 DISTRIBUCIÓN POR CATEGORÍA:")
            print(f"   ✅ PAGARÁ: {pagara:,} ({(pagara/total)*100:.1f}%)")
            print(f"   ⚠️  DUDOSO: {dudoso:,} ({(dudoso/total)*100:.1f}%)")
            print(f"   ❌ NO PAGARÁ: {no_pagara:,} ({(no_pagara/total)*100:.1f}%)")

        # Distribución de confianza
        if "Nivel_Confianza" in df_procesado.columns:
            confianza_dist = df_procesado["Nivel_Confianza"].value_counts()
            print(f"\n🎯 DISTRIBUCIÓN DE CONFIANZA:")
            for nivel in ["ALTA", "MEDIA", "BAJA"]:
                cantidad = confianza_dist.get(nivel, 0)
                porcentaje = (cantidad / total) * 100
                icono = "🟢" if nivel == "ALTA" else "🟡" if nivel == "MEDIA" else "🔴"
                print(f"   {icono} {nivel}: {cantidad:,} ({porcentaje:.1f}%)")

        # Casos prioritarios
        if (
            "Prediccion_Categoria" in df_procesado.columns
            and "Nivel_Confianza" in df_procesado.columns
        ):
            print(f"\n💡 RECOMENDACIONES DE ACCIÓN:")

            pagara_alta = len(
                df_procesado[
                    (df_procesado["Prediccion_Categoria"] == "PAGARÁ")
                    & (df_procesado["Nivel_Confianza"] == "ALTA")
                ]
            )

            if pagara_alta > 0:
                print(f"\n   🎯 PRIORIDAD MÁXIMA:")
                print(f"      • {pagara_alta:,} casos 'PAGARÁ' con alta confianza")
                print(f"      • Acción: Contactar inmediatamente")
                print(f"      • Probabilidad de éxito: >70%")

            dudosos = len(
                df_procesado[df_procesado["Prediccion_Categoria"] == "DUDOSO"]
            )
            if dudosos > 0:
                print(f"\n   ⚠️  REQUIEREN ANÁLISIS:")
                print(f"      • {dudosos:,} casos 'DUDOSO'")
                print(f"      • Acción: Evaluar caso por caso")
                print(f"      • Considerar: Historial de pagos y contexto")

            no_pagara_alta = len(
                df_procesado[
                    (df_procesado["Prediccion_Categoria"] == "NO PAGARÁ")
                    & (df_procesado["Nivel_Confianza"] == "ALTA")
                ]
            )

            if no_pagara_alta > 0:
                print(f"\n   ❌ BAJA PRIORIDAD:")
                print(
                    f"      • {no_pagara_alta:,} casos 'NO PAGARÁ' con alta confianza"
                )
                print(f"      • Acción: Derivar a estrategias especiales")
                print(f"      • Considerar: Refinanciamiento o condonación")

        # Casos que requieren revisión
        if "Requiere_Revision" in df_procesado.columns:
            revision = df_procesado["Requiere_Revision"].sum()
            if revision > 0:
                print(f"\n🔍 CASOS PARA REVISIÓN MANUAL:")
                print(f"   • Total: {revision:,} ({(revision/total)*100:.1f}%)")
                print(f"   • Criterio: Confianza < 50%")

        print("\n" + "=" * 80)
        print("✅ ANÁLISIS COMPLETADO - SISTEMA DE INTENCIÓN DE PAGO")
        print("=" * 80)
        print("🎯 Sistema especializado en detección de probabilidad de pago")
        print("🎯 Clasificación en 3 categorías con análisis contextual")
        print("🎯 Aprendizaje continuo mediante validación del usuario")
        print("=" * 80)

    def limpiar_memoria(self):
        """Libera memoria utilizada"""
        try:
            if hasattr(self, "df") and self.df is not None:
                del self.df
            if hasattr(self, "df_original") and self.df_original is not None:
                del self.df_original
            gc.collect()
        except:
            pass

    def ejecutar(self):
        """
        Método principal que ejecuta todo el flujo del programa

        Returns:
            True si la ejecución fue exitosa, False en caso contrario
        """
        archivo_procesado = None

        try:
            # Mostrar banner
            self.mostrar_banner()

            # Cargar o crear modelo
            print("🚀 Iniciando sistema de análisis con IA...")
            if not self.cargar_modelo():
                print("\n❌ PROCESO INTERRUMPIDO: Modelo no disponible")
                return False

            # Seleccionar archivo
            print("\n📂 Iniciando selección de archivo...")
            archivo = self.seleccionar_archivo()
            if not archivo:
                print("\n👋 PROCESO CANCELADO: No se seleccionó archivo")
                return False

            # Cargar Excel
            print(f"\n📊 Iniciando carga del archivo: {os.path.basename(archivo)}")
            if not self.cargar_excel(archivo):
                print("\n❌ PROCESO INTERRUMPIDO: Error al cargar Excel")
                return False

            # Verificar datos
            if len(self.df) == 0:
                print("\n❌ PROCESO INTERRUMPIDO: Sin datos válidos")
                return False

            print(f"✅ Archivo cargado: {len(self.df):,} registros disponibles")

            # Seleccionar columna de texto
            print("\n🔍 Iniciando selección de columna...")
            columna_texto = self.seleccionar_columna_texto()
            if not columna_texto:
                print("\n❌ PROCESO INTERRUMPIDO: No se seleccionó columna")
                return False

            print(f"✅ Columna seleccionada: '{columna_texto}'")

            # 🆕 Aplicar filtro de casos pagados
            print("\n🔍 Verificando casos ya pagados...")
            if not self.aplicar_filtro_casos_pagados():
                print("\n❌ PROCESO INTERRUMPIDO: Error en filtro")
                return False

            # Procesar con IA
            print(f"\n🤖 Iniciando análisis con IA...")
            if not self.procesar_con_ia_intencion_pago(columna_texto):
                print("\n❌ PROCESO INTERRUMPIDO: Error en procesamiento IA")
                return False

            print("✅ Análisis con IA completado")

            # Configurar salida
            print("\n💾 Configurando datos de salida...")
            df_a_guardar, mensaje_salida = self.configurar_salida_avanzada()

            if len(df_a_guardar) == 0:
                print("\n❌ PROCESO INTERRUMPIDO: No hay datos para guardar")
                return False

            print(f"✅ Configuración: {mensaje_salida}")

            # Guardar resultados
            print(f"\n💾 Iniciando guardado de resultados...")
            if not self.guardar_resultados(df_a_guardar, archivo):
                print("\n⚠️  ADVERTENCIA: Error al guardar")
                return False

            archivo_procesado = archivo
            print("✅ Resultados guardados exitosamente")

            # 🆕 Módulo de aprendizaje incremental
            print("\n" + "=" * 80)
            try:
                self.sistema_aprendizaje.ejecutar_aprendizaje(self.df, columna_texto)
            except Exception as e:
                print(f"⚠️  Error en aprendizaje: {e}")

            # Mostrar resumen final
            self.mostrar_resumen_final(df_a_guardar)

            # Estadísticas finales
            print(f"\n📋 PROCESO COMPLETADO:")
            print(f"   • Archivo original: {os.path.basename(archivo)}")
            if archivo_procesado:
                print(f"   • Archivo resultado: {os.path.basename(archivo_procesado)}")
            print(f"   • Tiempo: Completado exitosamente")

            return True

        except KeyboardInterrupt:
            print("\n\n⚠️  PROCESO INTERRUMPIDO POR EL USUARIO")
            return False

        except MemoryError:
            print("\n\n❌ ERROR DE MEMORIA: Archivo demasiado grande")
            print("💡 Cierre otras aplicaciones o divida el archivo")
            return False

        except Exception as e:
            print(f"\n\n❌ ERROR INESPERADO: {e}")
            print(f"🔍 Tipo: {type(e).__name__}")
            import traceback

            traceback.print_exc()
            return False

        finally:
            try:
                self.limpiar_memoria()
                print("\n🧹 Memoria liberada")
            except:
                pass

            print("\n👋 Presione Enter para finalizar...")
            try:
                input()
            except:
                pass


# ============================================================================
# FUNCIÓN PRINCIPAL
# ============================================================================


def main():
    """
    Función principal del programa
    """
    arana = None

    try:
        print("=" * 80)
        print("🔧 Inicializando Araña Detectora de Intención de Pago...")
        print("🤖 Sistema especializado en clasificación de probabilidad de pago")
        print("=" * 80)

        arana = ArañaDetectoraPago()
        resultado = arana.ejecutar()

        if resultado:
            print("\n" + "=" * 80)
            print("🎉 PROGRAMA EJECUTADO EXITOSAMENTE")
            print("=" * 80)
            print("📊 Beneficios del sistema:")
            print("   • Clasificación automática en 3 categorías")
            print("   • Análisis contextual especializado en cobranza")
            print("   • Aprendizaje continuo del usuario")
            print("   • Modo Asistido al alcanzar 85% precisión")
            print("=" * 80)
        else:
            print("\n⚠️  Programa terminado con advertencias")

    except ImportError as e:
        print(f"❌ Error de dependencias: {e}")
        print("💡 Instale las librerías:")
        print("   pip install pandas openpyxl xlrd joblib scikit-learn")

    except Exception as e:
        print(f"❌ Error crítico: {e}")
        import traceback

        traceback.print_exc()

    finally:
        if arana:
            try:
                arana.limpiar_memoria()
            except:
                pass

        print("\n👋 Finalizando aplicación...")
        try:
            input("Presione Enter para cerrar...")
        except:
            pass


if __name__ == "__main__":
    main()
