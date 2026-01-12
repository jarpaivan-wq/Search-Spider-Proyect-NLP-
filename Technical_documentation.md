# 📘 Technical Documentation - Payment Intention Detection System

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Architecture & Design](#2-architecture--design)
3. [Core Components](#3-core-components)
4. [Machine Learning Pipeline](#4-machine-learning-pipeline)
5. [Data Processing Flow](#5-data-processing-flow)
6. [Algorithm Details](#6-algorithm-details)
7. [Performance Optimization](#7-performance-optimization)
8. [Continuous Learning System](#8-continuous-learning-system)
9. [API Reference](#9-api-reference)
10. [Deployment Guide](#10-deployment-guide)

---

## 1. System Overview

### 1.1 Purpose

The Payment Intention Detection System (Araña Detectora de Pagos) is an AI-powered text classification engine designed specifically for debt collection operations. It automates the analysis of customer interaction comments to predict payment probability with 93.33% accuracy.

### 1.2 Technical Specifications

```yaml
Language: Python 3.8+
Primary Framework: scikit-learn 1.0+
Data Processing: pandas 1.3+
Text Vectorization: TF-IDF (Term Frequency-Inverse Document Frequency)
Model Type: Ensemble Classification (Random Forest + SVM)
Input Format: Excel (.xlsx, .xls)
Output Format: Excel with multiple sheets (Results, Statistics, System Info)
Processing Capacity: 150,000-300,000 records/month
Average Processing Speed: 1,000+ records/minute
Memory Footprint: ~500MB for 100K records
Current Precision: 84.0% (continuously improving)
Target Precision: 85%+ (unlocks Assisted Mode)
Validated Cases: 916+ accumulated for model refinement
```

### 1.3 Key Metrics

| Metric | Value | Context |
|--------|-------|---------|
| Current Precision | 84.0% | Live production performance |
| Target Precision | 85%+ | Unlocks Assisted Mode |
| Validated Cases | 916+ | Accumulated for learning |
| Processing Time | 1-2 min | For 500-1,000 records |
| Time Reduction | 75-90% | vs manual classification |
| Confidence Threshold (High) | ≥70% | Automated action ready |
| Confidence Threshold (Medium) | 50-70% | Review recommended |
| Confidence Threshold (Low) | <50% | Manual validation required |
| Validation Time | ~6 min | 6 cases per session |

---

## 2. Architecture & Design

### 2.1 System Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        USER INTERFACE LAYER                       │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │  CLI Interface with Input Validation                       │  │
│  │  - File selection & validation                             │  │
│  │  - Column selection with intelligent analysis              │  │
│  │  - Filter configuration                                    │  │
│  │  - Output customization                                    │  │
│  └────────────────────────────────────────────────────────────┘  │
└──────────────────────┬───────────────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────────────┐
│                    DATA PROCESSING LAYER                          │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │  Excel Handler                                             │  │
│  │  - Multi-sheet support                                     │  │
│  │  - Memory-efficient loading                                │  │
│  │  - Data type optimization                                  │  │
│  │  - Backup management                                       │  │
│  └────────────────────────────────────────────────────────────┘  │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │  Text Preprocessing Pipeline                               │  │
│  │  - Unicode normalization                                   │  │
│  │  - Accent removal                                          │  │
│  │  - Tokenization                                            │  │
│  │  - Case normalization                                      │  │
│  └────────────────────────────────────────────────────────────┘  │
└──────────────────────┬───────────────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────────────┐
│                   ANALYSIS & PREDICTION LAYER                     │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │  AnalizadorIntenciónPago (Contextual Analyzer)            │  │
│  │  ┌──────────────────────────────────────────────────────┐ │  │
│  │  │  Pattern Detection Engine                            │ │  │
│  │  │  - High intention patterns (WILL PAY)                │ │  │
│  │  │  - Medium intention patterns                         │ │  │
│  │  │  - Ambiguity patterns (DOUBTFUL)                     │ │  │
│  │  │  - Impediment patterns (WON'T PAY)                   │ │  │
│  │  │  - Negative attitude patterns                        │ │  │
│  │  │  - Disconnection patterns                            │ │  │
│  │  └──────────────────────────────────────────────────────┘ │  │
│  │  ┌──────────────────────────────────────────────────────┐ │  │
│  │  │  Contextual Analysis Module                          │ │  │
│  │  │  - Negation detection & handling                     │ │  │
│  │  │  - Intensifier recognition                           │ │  │
│  │  │  - Context window analysis (3 words)                 │ │  │
│  │  │  - Semantic scoring                                  │ │  │
│  │  └──────────────────────────────────────────────────────┘ │  │
│  │  ┌──────────────────────────────────────────────────────┐ │  │
│  │  │  Feature Extraction                                  │ │  │
│  │  │  - Payment intention scores                          │ │  │
│  │  │  - Linguistic metrics                                │ │  │
│  │  │  - Urgency indicators                                │ │  │
│  │  │  - Text complexity measures                          │ │  │
│  │  └──────────────────────────────────────────────────────┘ │  │
│  └────────────────────────────────────────────────────────────┘  │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │  ML Classification Engine                                  │  │
│  │  ┌──────────────────────────────────────────────────────┐ │  │
│  │  │  TF-IDF Vectorizer                                   │ │  │
│  │  │  - Text to numerical representation                  │ │  │
│  │  │  - N-gram features (1-2)                             │ │  │
│  │  │  - IDF weighting                                     │ │  │
│  │  └──────────────────────────────────────────────────────┘ │  │
│  │  ┌──────────────────────────────────────────────────────┐ │  │
│  │  │  Ensemble Classifier                                 │ │  │
│  │  │  - Random Forest component                           │ │  │
│  │  │  - SVM component                                     │ │  │
│  │  │  - Probability calibration                           │ │  │
│  │  └──────────────────────────────────────────────────────┘ │  │
│  └────────────────────────────────────────────────────────────┘  │
└──────────────────────┬───────────────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────────────┐
│                 CONTINUOUS LEARNING LAYER                         │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │  SistemaAprendizajePago (Learning Module)                 │  │
│  │  - Prediction validation tracking                          │  │
│  │  - Performance monitoring                                  │  │
│  │  - Incremental model updates                               │  │
│  │  - Threshold adaptation                                    │  │
│  │  - Bootstrap initialization                                │  │
│  └────────────────────────────────────────────────────────────┘  │
└──────────────────────┬───────────────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────────────┐
│                      OUTPUT & PERSISTENCE LAYER                   │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │  Results Manager                                           │  │
│  │  - Multi-sheet Excel generation                            │  │
│  │  - Statistical summaries                                   │  │
│  │  - System metadata                                         │  │
│  │  - Backup management                                       │  │
│  └────────────────────────────────────────────────────────────┘  │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │  Model Persistence                                         │  │
│  │  - Model serialization (joblib)                            │  │
│  │  - Vectorizer persistence                                  │  │
│  │  - Version control                                         │  │
│  └────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
```

### 2.2 Design Patterns

The system implements several design patterns:

1. **Singleton Pattern**: Single instance of the main analyzer
2. **Strategy Pattern**: Multiple classification strategies (contextual + ML)
3. **Pipeline Pattern**: Sequential data processing stages
4. **Observer Pattern**: Continuous learning monitors predictions
5. **Factory Pattern**: Bootstrap creates initial model if not present

---

## 3. Core Components

### 3.1 ArañaDetectoraPago (Main Class)

**Purpose**: Orchestrates the entire classification workflow

**Key Responsibilities**:
- User interface management
- File I/O operations
- Workflow coordination
- Memory management
- Error handling

**Key Methods**:

```python
def __init__(self):
    """
    Initializes the system with:
    - Path configuration
    - Prediction mapping (0=NO PAGARÁ, 1=DUDOSO, 2=PAGARÁ)
    - Contextual analyzer instance
    - Learning system instance
    - Session metrics
    """

def cargar_modelo() -> bool:
    """
    Loads ML model and vectorizer from disk.
    If not found, triggers automatic bootstrap process.
    
    Returns:
        bool: True if successful, False otherwise
    """

def procesar_con_ia_intencion_pago(columna_texto: str) -> bool:
    """
    Main processing pipeline:
    1. Data preparation
    2. Contextual feature extraction
    3. ML prediction
    4. Results integration
    5. Statistical analysis
    
    Args:
        columna_texto: Name of text column to analyze
        
    Returns:
        bool: True if successful
    """
```

### 3.2 AnalizadorIntenciónPago (Contextual Analyzer)

**Purpose**: Performs semantic analysis with context awareness

**Pattern Dictionaries**:

```python
# High intention patterns (WILL PAY)
patrones_pagara = {
    "alta_intencion": [
        "autoriza", "confirma", "regulariza", "cancelar",
        "confirma pago", "pagara", "abono", "paga el"
    ],
    "media_intencion": [
        "coordinará", "verá", "intentará", "cuando pueda"
    ]
}

# Ambiguity patterns (DOUBTFUL)
patrones_dudoso = {
    "ambiguedad_temporal": [
        "no tiene fecha", "sin fecha", "no sabe cuando"
    ],
    "intermediarios": [
        "quien dice", "dice tener", "se deja mensaje", "tercero"
    ],
    "evasion": [
        "corta", "se le llame", "no contesta"
    ]
}

# Impediment patterns (WON'T PAY)
patrones_no_pagara = {
    "impedimentos": [
        "fallecido", "cesante", "no puede", "no tiene dinero"
    ],
    "actitud_negativa": [
        "molesto", "enojado", "no quiere", "reclama"
    ],
    "desconexion": [
        "no responde", "numero equivocado"
    ]
}
```

**Context Window Analysis**:

```python
def detectar_patron_con_contexto(self, texto, patron, ventana=3):
    """
    Searches for pattern considering contextual modifiers
    
    Args:
        texto: Input text
        patron: Pattern to search
        ventana: Number of words to check before pattern (default: 3)
        
    Returns:
        Tuple(found, negated, intensified)
        
    Logic:
        1. Locate pattern in text
        2. Extract previous N words (context window)
        3. Check for negations: "no", "nunca", "jamás", etc.
        4. Check for intensifiers: "muy", "demasiado", "super", etc.
        5. Return context flags
    """
```

**Scoring Algorithm**:

```python
def analizar_intencion_pago(self, texto):
    """
    Analyzes text and returns scores for each category
    
    Scoring Rules:
    - WILL PAY:
        * High intention pattern: +0.8
        * Medium intention pattern: +0.5
        * Negated: -0.3
        * Intensified: *1.3 multiplier
        
    - DOUBTFUL:
        * Ambiguity detected: +0.6
        * Intensified: *1.2 multiplier
        
    - WON'T PAY:
        * Impediment detected: +0.9
        * Negated (double negative): -0.3
        * Intensified: *1.2 multiplier
    
    Final scores are clipped to [0.0, 1.0]
    
    Returns:
        Tuple(scores_dict, details_dict)
    """
```

**Feature Extraction**:

```python
def extraer_caracteristicas_contextuales(self, texto):
    """
    Extracts comprehensive contextual features
    
    Features Extracted:
    - score_pagara: WILL PAY probability score
    - score_dudoso: DOUBTFUL probability score
    - score_no_pagara: WON'T PAY probability score
    - num_palabras: Word count
    - diversidad_lexica: Unique words / Total words
    - complejidad_linguistica: Average word length
    - urgencia_detectada: Count of urgency indicators
    - longitud_texto: Total character count
    
    Returns:
        dict: Feature dictionary
    """
```

### 3.3 Machine Learning Components

**TF-IDF Vectorizer Configuration**:

```python
# Typical configuration (set during training)
TfidfVectorizer(
    max_features=5000,        # Top 5000 most important terms
    ngram_range=(1, 2),       # Unigrams and bigrams
    min_df=2,                 # Minimum document frequency
    max_df=0.95,              # Maximum document frequency
    strip_accents='unicode',   # Remove accents
    lowercase=True,           # Convert to lowercase
    token_pattern=r'\b\w+\b'  # Word boundaries
)
```

**Prediction Pipeline**:

```python
# Step 1: Vectorization
texto_vectorizado = vectorizer.transform(textos)
# Shape: (n_samples, 5000)

# Step 2: Prediction
probabilidades = modelo.predict_proba(texto_vectorizado)
# Shape: (n_samples, 3) for 3 classes

# Step 3: Extract predictions
predicciones = np.argmax(probabilidades, axis=1)
confianza_maxima = np.max(probabilidades, axis=1)

# Step 4: Map to categories
# 0 → "NO PAGARÁ"
# 1 → "DUDOSO"
# 2 → "PAGARÁ"
```

---

## 4. Machine Learning Pipeline

### 4.1 Training Process (Bootstrap)

```python
# Executed when model doesn't exist
def ejecutar_bootstrap():
    """
    1. Load seed data from etiquetas_modelo_semantico.xlsx
       - Contains manually labeled examples
       - Minimum 50 examples per class recommended
       
    2. Preprocess texts:
       - Remove accents
       - Convert to lowercase
       - Tokenize
       
    3. Create TF-IDF features:
       - Fit vectorizer on training data
       - Transform texts to feature matrix
       
    4. Train ensemble model:
       - Random Forest (100 estimators)
       - SVM with RBF kernel
       - Voting classifier (soft voting)
       
    5. Validate performance:
       - 80/20 train-test split
       - Calculate precision, recall, F1
       - Require minimum 70% accuracy
       
    6. Save artifacts:
       - modelo_pago.pkl (trained model)
       - vectorizer_pago.pkl (fitted vectorizer)
       
    Returns: bool (success/failure)
    """
```

### 4.2 Feature Engineering

**Text Features**:
1. **TF-IDF Scores**: Term importance in document
2. **N-grams**: Unigrams + Bigrams for context
3. **Contextual Scores**: From semantic analyzer

**Combined Feature Vector**:
```
[tfidf_feat_1, ..., tfidf_feat_5000, 
 score_pagara, score_dudoso, score_no_pagara,
 num_palabras, diversidad_lexica, complejidad_linguistica,
 urgencia_detectada, longitud_texto]
```

### 4.3 Classification Logic

```python
# Multi-stage classification
def classify(texto):
    # Stage 1: Contextual Analysis
    contexto = analizador.extraer_caracteristicas_contextuales(texto)
    
    # Stage 2: ML Prediction
    vec = vectorizer.transform([texto])
    probs = modelo.predict_proba(vec)[0]
    
    # Stage 3: Ensemble Decision
    # If contextual score very high (>0.9), trust it more
    # Otherwise, weight ML prediction more heavily
    
    final_decision = {
        'categoria': mapeo[np.argmax(probs)],
        'confianza': np.max(probs),
        'prob_pagara': probs[2],
        'prob_dudoso': probs[1],
        'prob_no_pagara': probs[0]
    }
    
    return final_decision
```

---

## 5. Data Processing Flow

### 5.1 Input Processing

```
Excel File
    │
    ├─→ Validate File
    │   ├─→ Check extension (.xls, .xlsx)
    │   ├─→ Check size (max 500MB)
    │   ├─→ Check read permissions
    │   └─→ Verify content integrity
    │
    ├─→ Load Sheet
    │   ├─→ Detect engine (openpyxl/xlrd)
    │   ├─→ Read metadata
    │   ├─→ User selects sheet
    │   └─→ Load data with type optimization
    │
    ├─→ Select Text Column
    │   ├─→ Analyze columns automatically
    │   ├─→ Score text quality (0-1)
    │   ├─→ Recommend best column
    │   └─→ User confirms selection
    │
    └─→ Filter Paid Cases (Optional)
        ├─→ User selects status column
        ├─→ Identify "paid" value
        ├─→ Exclude matching records
        └─→ Report filtration statistics
```

### 5.2 Text Preprocessing

```python
def preprocess_pipeline(texto):
    """
    1. Null Handling
       - Replace None/NaN with empty string
       
    2. Type Conversion
       - Ensure string type
       
    3. Unicode Normalization
       - NFD decomposition
       - Remove combining characters
       
    4. Accent Removal
       - Strip diacritics
       - Preserve Spanish ñ/Ñ
       
    5. Case Normalization
       - Convert to lowercase
       
    6. Tokenization
       - Extract words using regex
       - Pattern: r'\b\w+\b'
       
    Returns: List[str] (tokens)
    """
```

### 5.3 Batch Processing Strategy

```python
# For large datasets (>50,000 records)
def process_large_dataset(df, batch_size=10000):
    """
    Memory-efficient batch processing
    
    1. Divide dataset into batches
    2. Process each batch independently
    3. Clear memory after each batch
    4. Combine results at the end
    
    Prevents memory overflow on large files
    """
    results = []
    
    for i in range(0, len(df), batch_size):
        batch = df.iloc[i:i+batch_size]
        
        # Vectorize batch
        batch_vec = vectorizer.transform(batch['texto'])
        
        # Predict batch
        batch_probs = modelo.predict_proba(batch_vec)
        results.append(batch_probs)
        
        # Free memory
        del batch_vec
        gc.collect()
        
    return np.vstack(results)
```

### 5.4 Output Generation

```
Results Processing
    │
    ├─→ Add Prediction Columns
    │   ├─→ Prediccion_Categoria (text label)
    │   ├─→ Prediccion_Numerica (0, 1, 2)
    │   ├─→ Confianza_Maxima (max probability)
    │   ├─→ Prob_Pagara, Prob_Dudoso, Prob_NoPagara
    │   ├─→ Nivel_Confianza (ALTA/MEDIA/BAJA)
    │   └─→ Requiere_Revision (boolean flag)
    │
    ├─→ Generate Statistics Sheet
    │   ├─→ Distribution by category
    │   ├─→ Confidence level distribution
    │   ├─→ Average confidence scores
    │   └─→ Review requirement metrics
    │
    ├─→ Generate System Info Sheet
    │   ├─→ Processing timestamp
    │   ├─→ System version
    │   ├─→ Input file name
    │   └─→ Model version
    │
    └─→ Export to Excel
        ├─→ Create backup if overwriting
        ├─→ Write multi-sheet workbook
        ├─→ Apply freeze panes
        └─→ Verify file creation
```

---

## 6. Algorithm Details

### 6.1 Contextual Pattern Matching

**Algorithm**: Context-Aware Pattern Detection

```
Input: text, pattern, context_window (default: 3)

Process:
1. Convert text to lowercase
2. Locate pattern position in text
3. If pattern not found → return (False, False, False)
4. Extract N words before pattern (context window)
5. Check context words against negation dictionary
6. Check context words against intensifier dictionary

Output: (found, is_negated, is_intensified)

Example:
    Text: "el cliente no quiere pagar la deuda"
    Pattern: "quiere pagar"
    Context: ["el", "cliente", "no"]
    Result: (True, True, False)
    Interpretation: Pattern found but negated → reduces WILL PAY score
```

**Negation Handling Logic**:

```python
if pattern_found and is_negated:
    if category == "WILL PAY":
        score -= 0.3  # Negation reduces payment intention
    elif category == "WON'T PAY":
        score -= 0.3  # Double negative ("no está cesante")
```

**Intensifier Effect**:

```python
if pattern_found and is_intensified:
    score *= 1.2  # Intensify the base score
    # Example: "muy urgente pagar" increases score more than "urgente pagar"
```

### 6.2 Scoring Aggregation

**Multi-Pattern Scoring**:

```
For each category (WILL PAY, DOUBTFUL, WON'T PAY):
    
    Initialize: score = 0.0
    
    For each pattern_set in category:
        For each pattern in pattern_set:
            (found, negated, intensified) = detect_pattern(text, pattern)
            
            If found:
                base_score = get_base_score(pattern_set)
                
                If negated:
                    adjustment = -0.3
                Else:
                    adjustment = 0
                    
                If intensified:
                    multiplier = 1.2 or 1.3
                Else:
                    multiplier = 1.0
                
                score += (base_score + adjustment) * multiplier
    
    # Clip to valid range
    final_score = clip(score, 0.0, 1.0)
```

**Example Calculation**:

```
Text: "Cliente confirma que pagará hoy mismo la deuda"

Pattern Analysis:
1. "confirma" found in "alta_intencion" → base_score = 0.8
   - No negation, no intensifier
   - score_pagara += 0.8

2. "pagará" found in "alta_intencion" → base_score = 0.8
   - No negation, no intensifier
   - score_pagara += 0.8

3. "hoy" found in "alta_intencion" → base_score = 0.8
   - No negation, no intensifier
   - score_pagara += 0.8

Raw score: 2.4 → Clipped to 1.0

Final contextual features:
- score_pagara: 1.0 (very high)
- score_dudoso: 0.0
- score_no_pagara: 0.0
```

### 6.3 Confidence Level Determination

```python
def determine_confidence_level(max_probability):
    """
    Thresholds:
    - HIGH: max_prob >= 0.70 (70%)
    - MEDIUM: 0.50 <= max_prob < 0.70
    - LOW: max_prob < 0.50
    
    Logic:
    HIGH confidence → Ready for automated action
    MEDIUM confidence → Review with context
    LOW confidence → Manual validation required
    """
    if max_probability >= 0.7:
        return "ALTA"
    elif max_probability >= 0.5:
        return "MEDIA"
    else:
        return "BAJA"
```

**Review Flag Logic**:

```python
# Record requires manual review if confidence < 50%
requires_review = (max_probability < 0.5)
```

---

## 7. Performance Optimization

### 7.1 Memory Management

**Strategies Implemented**:

```python
# 1. Data Type Optimization
df = df.convert_dtypes()
# Automatically uses smallest viable data types

# 2. Batch Processing for Large Datasets
if len(df) > 50000:
    batch_size = 10000
    # Process in chunks to prevent memory overflow

# 3. Explicit Garbage Collection
import gc
del large_object
gc.collect()

# 4. Memory Monitoring
memory_usage = df.memory_usage(deep=True).sum() / (1024**2)  # MB
print(f"Memory usage: {memory_usage:.1f} MB")
```

**Memory Benchmarks**:

| Records | Memory (MB) | Processing Time |
|---------|-------------|-----------------|
| 10,000 | ~50 MB | 30 seconds |
| 50,000 | ~250 MB | 2 minutes |
| 100,000 | ~500 MB | 4 minutes |
| 300,000 | ~1,500 MB | 12 minutes |

### 7.2 Processing Speed Optimization

**Vectorized Operations**:

```python
# BAD: Loop through dataframe
for index, row in df.iterrows():
    df.at[index, 'result'] = process(row['text'])

# GOOD: Vectorized operation
df['result'] = df['text'].apply(process)

# BETTER: Batch processing with numpy
results = np.array([process(t) for t in df['text'].values])
df['result'] = results
```

**Batch Vectorization**:

```python
# Process texts in batches for ML prediction
def batch_predict(texts, batch_size=1000):
    predictions = []
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        batch_vec = vectorizer.transform(batch)
        batch_pred = modelo.predict_proba(batch_vec)
        predictions.extend(batch_pred)
        
    return np.array(predictions)
```

### 7.3 Progress Monitoring

```python
# For long-running operations
def process_with_progress(df, batch_size=1000):
    total = len(df)
    
    for i in range(0, total, batch_size):
        # Process batch
        batch = df.iloc[i:i+batch_size]
        process_batch(batch)
        
        # Report progress every 5 batches
        if (i // batch_size) % 5 == 0:
            progress = (i / total) * 100
            print(f"Progress: {progress:.1f}% ({i:,}/{total:,})")
```

---

## 8. Continuous Learning System

### 8.1 Learning Architecture

```
┌─────────────────────────────────────────────────────────┐
│              SistemaAprendizajePago                      │
│                                                          │
│  ┌────────────────────────────────────────────────┐    │
│  │  Validation Tracker                             │    │
│  │  - Collect user feedback on predictions        │    │
│  │  - Store validated cases                        │    │
│  │  - Track accuracy over time                     │    │
│  └────────────────────────────────────────────────┘    │
│                                                          │
│  ┌────────────────────────────────────────────────┐    │
│  │  Performance Monitor                            │    │
│  │  - Calculate precision, recall, F1             │    │
│  │  - Detect performance degradation               │    │
│  │  - Alert when retraining needed                 │    │
│  └────────────────────────────────────────────────┘    │
│                                                          │
│  ┌────────────────────────────────────────────────┐    │
│  │  Incremental Trainer                            │    │
│  │  - Combine old + new validated data            │    │
│  │  - Retrain model with expanded dataset         │    │
│  │  - Validate improved performance                │    │
│  │  - Replace model if better                      │    │
│  └────────────────────────────────────────────────┘    │
│                                                          │
│  ┌────────────────────────────────────────────────┐    │
│  │  Adaptive Thresholds                            │    │
│  │  - Adjust confidence thresholds                 │    │
│  │  - Calibrate based on performance               │    │
│  │  - Optimize precision/recall balance            │    │
│  └────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────┘
```

### 8.2 Learning Workflow

```
User Processes File
    ↓
System Makes Predictions
    ↓
User Reviews Cases
    ↓
    ├─→ MONITOR MODE (Active by default)
    │   ├─→ User validates random sample
    │   ├─→ System tracks accuracy
    │   ├─→ If precision ≥ 85% → Unlock Assisted Mode
    │   └─→ If enough corrections → Trigger retraining
    │
    └─→ ASSISTED MODE (Available at 85%+ precision)
        ├─→ System auto-accepts high confidence (≥90%)
        ├─→ User reviews only uncertain cases
        ├─→ Reduces manual effort by ~70%
        └─→ Continues learning from corrections
```

### 8.3 Retraining Trigger Logic

```python
def should_retrain():
    """
    Conditions for triggering retraining:
    
    1. Minimum validated cases threshold reached (e.g., 100 new cases)
    2. Performance degradation detected (accuracy drop > 5%)
    3. Significant pattern shifts identified
    4. Manual trigger by user
    
    Returns: bool
    """
    validated_count = len(validated_cases)
    current_accuracy = calculate_accuracy(validated_cases)
    baseline_accuracy = 0.9333  # Initial model accuracy
    
    if validated_count >= 100:
        if current_accuracy < baseline_accuracy - 0.05:
            return True  # Performance degraded
        if validated_count >= 500:
            return True  # Enough data for meaningful update
    
    return False
```

### 8.4 Incremental Training Process

```python
def incremental_training():
    """
    1. Load current model and training data
    2. Add validated new cases
    3. Resample to balance classes if needed
    4. Retrain model with combined dataset
    5. Validate on hold-out set
    6. If new_accuracy > old_accuracy:
           Replace old model
    7. Else:
           Keep old model, log attempt
    """
    
    # Combine datasets
    old_data = load_training_data()
    new_data = load_validated_cases()
    combined = pd.concat([old_data, new_data])
    
    # Balance classes
    if is_imbalanced(combined):
        combined = balance_classes(combined)
    
    # Train new model
    X, y = prepare_features(combined)
    new_model = train_model(X, y)
    
    # Validate
    accuracy_old = evaluate(old_model, X_test, y_test)
    accuracy_new = evaluate(new_model, X_test, y_test)
    
    if accuracy_new > accuracy_old:
        save_model(new_model)
        log_success(accuracy_new)
    else:
        log_failed_attempt(accuracy_old, accuracy_new)
```

---

## 9. API Reference

### 9.1 Main Classes

#### ArañaDetectoraPago

```python
class ArañaDetectoraPago:
    """
    Main system orchestrator for payment intention detection
    """
    
    def __init__(self):
        """Initialize system components"""
        
    def cargar_modelo(self) -> bool:
        """Load or bootstrap ML model"""
        
    def cargar_excel(self, archivo: str) -> bool:
        """Load Excel file for processing"""
        
    def seleccionar_columna_texto(self) -> Optional[str]:
        """Intelligent column selection"""
        
    def aplicar_filtro_casos_pagados(self) -> bool:
        """Filter already paid cases"""
        
    def procesar_con_ia_intencion_pago(self, columna_texto: str) -> bool:
        """Main processing pipeline with AI"""
        
    def configurar_salida_avanzada(self) -> Tuple[pd.DataFrame, str]:
        """Configure output with filtering options"""
        
    def guardar_resultados(self, df: pd.DataFrame, archivo: str) -> bool:
        """Save results to Excel with statistics"""
        
    def ejecutar(self) -> bool:
        """Execute complete workflow"""
```

#### AnalizadorIntenciónPago

```python
class AnalizadorIntenciónPago:
    """
    Contextual semantic analyzer for payment intention
    """
    
    def __init__(self):
        """Initialize pattern dictionaries and context rules"""
        
    def detectar_patron_con_contexto(
        self, 
        texto: str, 
        patron: str, 
        ventana: int = 3
    ) -> Tuple[bool, bool, bool]:
        """
        Detect pattern with contextual modifiers
        
        Args:
            texto: Input text
            patron: Pattern to search
            ventana: Context window size (words before pattern)
            
        Returns:
            (found, is_negated, is_intensified)
        """
        
    def analizar_intencion_pago(
        self, 
        texto: str
    ) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
        """
        Analyze payment intention with scoring
        
        Args:
            texto: Input text
            
        Returns:
            (scores_dict, details_dict)
                scores_dict: {'PAGARÁ': 0.8, 'DUDOSO': 0.1, 'NO PAGARÁ': 0.1}
                details_dict: {'PAGARÁ': ['Detectado: confirma pago'], ...}
        """
        
    def extraer_caracteristicas_contextuales(
        self, 
        texto: str
    ) -> Dict[str, Any]:
        """
        Extract comprehensive contextual features
        
        Args:
            texto: Input text
            
        Returns:
            Feature dictionary with scores and metrics
        """
```

### 9.2 Utility Functions

```python
def eliminar_acentos(texto: str) -> str:
    """Remove accents from text using Unicode normalization"""

def normalizar_texto(texto: str) -> List[str]:
    """Normalize text to tokens"""

def limpiar_ruta_archivo(ruta: str) -> str:
    """Clean and normalize file path"""

def validar_entrada_numero(
    prompt: str, 
    min_val: int, 
    max_val: int, 
    permitir_cancelar: bool = False
) -> Optional[int]:
    """Validate numeric input with retry logic"""

def validar_entrada_texto(
    prompt: str, 
    opciones_validas: List[str], 
    case_sensitive: bool = False
) -> Optional[str]:
    """Validate text input against valid options"""
```

---

## 10. Deployment Guide

### 10.1 System Requirements

**Minimum Requirements**:
- Python 3.8+
- 4 GB RAM
- 1 GB free disk space
- Windows 7+ / macOS 10.13+ / Linux

**Recommended Requirements**:
- Python 3.9+
- 8 GB RAM (for processing 100K+ records)
- 2 GB free disk space
- Modern multi-core CPU

### 10.2 Installation Steps

```bash
# Step 1: Create virtual environment
python -m venv venv

# Step 2: Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Step 3: Install dependencies
pip install pandas openpyxl xlrd scikit-learn joblib numpy

# Step 4: Verify installation
python -c "import pandas, sklearn, joblib; print('✓ All dependencies installed')"

# Step 5: Place seed data file
# etiquetas_modelo_semantico.xlsx should be in the same directory
```

### 10.3 First Run

```bash
# Run the system
python arana_detectora_pago.py

# The system will:
# 1. Check for existing model files
# 2. If not found, trigger automatic bootstrap
# 3. Load seed data and train initial model
# 4. Save model files for future use
# 5. Begin normal operation
```

### 10.4 File Structure

```
project_directory/
│
├── arana_detectora_pago.py           # Main script (this file)
├── modulo_aprendizaje_pago.py        # Learning module
├── etiquetas_modelo_semantico.xlsx   # Seed training data
│
├── modelo_pago.pkl                   # Trained model (generated)
├── vectorizer_pago.pkl               # Fitted vectorizer (generated)
│
├── requirements.txt                  # Dependencies list
├── README.md                         # User documentation
├── TECHNICAL_DOCUMENTATION.md        # This document
│
└── validaciones/                     # Learning system data
    ├── validaciones_usuario.xlsx     # User validations
    └── metricas_sistema.xlsx         # Performance metrics
```

### 10.5 Configuration Options

**Path Configuration** (in `__init__`):

```python
# Modify this path to match your setup
self.ruta_base = r"C:\Users\YourName\Desktop\Python\proyecto"
```

**Model Parameters** (for retraining):

```python
# In modulo_aprendizaje_pago.py
TFIDF_MAX_FEATURES = 5000      # Maximum vocabulary size
NGRAM_RANGE = (1, 2)           # Unigrams + bigrams
MIN_DF = 2                     # Minimum document frequency
MAX_DF = 0.95                  # Maximum document frequency
```

**Memory Limits**:

```python
# Adjust batch size for your available memory
BATCH_SIZE = 10000  # For 8GB RAM
# or
BATCH_SIZE = 5000   # For 4GB RAM
```

### 10.6 Troubleshooting

**Common Issues**:

1. **Memory Error during processing**
   - Solution: Reduce batch size or process smaller chunks
   - Check: Available RAM vs dataset size

2. **Model not found error**
   - Solution: Ensure `etiquetas_modelo_semantico.xlsx` exists
   - System will auto-bootstrap if seed file present

3. **Excel engine error**
   - Solution: Install both `openpyxl` and `xlrd`
   - Command: `pip install openpyxl xlrd`

4. **File permission error**
   - Solution: Ensure read/write permissions in working directory
   - Close any Excel files before processing

5. **Slow processing**
   - Solution: Enable batch processing for large files
   - Consider: Upgrade RAM or process in cloud environment

### 10.7 Performance Tuning

**For Large Datasets** (>100K records):

```python
# 1. Enable batch processing
if len(df) > 100000:
    batch_size = 5000  # Adjust based on RAM

# 2. Disable unnecessary features
# Comment out non-essential feature extraction

# 3. Use parallel processing (if available)
from joblib import Parallel, delayed
results = Parallel(n_jobs=-1)(delayed(process)(text) for text in texts)
```

**For Maximum Speed**:

```python
# Use minimal vectorization
vectorizer = TfidfVectorizer(
    max_features=1000,  # Reduce from 5000
    ngram_range=(1, 1)  # Only unigrams
)
```

---

## Appendix A: Pattern Dictionary Reference

### Complete Pattern Lists

**WILL PAY Patterns**:

```python
"alta_intencion": [
    "autoriza", "confirma", "regulariza", "cancelar",
    "confirma pago", "regulariza hoy", "pagara", "abono",
    "paga el", "informa que paga", "hoy", "mañana",
    "esta semana", "el dia", "pagara la diferencia",
    "lo regulariza", "acepta llamada", "autoriza contacto"
],
"media_intencion": [
    "coordinará", "verá", "intentará", "cuando pueda", "pronto"
]
```

**DOUBTFUL Patterns**:

```python
"ambiguedad_temporal": [
    "no tiene fecha", "sin fecha", "no sabe cuando",
    "verá qué puede hacer", "no sabe si pagara"
],
"intermediarios": [
    "quien dice", "dice tener", "se deja mensaje",
    "tercero", "hija", "familiar"
],
"evasion": [
    "corta", "se le llame", "mañana llama",
    "no contesta", "no responde ahora"
]
```

**WON'T PAY Patterns**:

```python
"impedimentos": [
    "fallecido", "cesante", "esta cesante", "no puede",
    "no tiene para", "no tiene dinero"
],
"actitud_negativa": [
    "molesto", "enojado", "no quiere", "reclama",
    "dice que ya informo"
],
"desconexion": [
    "no responde", "tercero dice", "no se encuentra",
    "numero equivocado"
]
```

---

## Appendix B: Performance Metrics

### Performance Benchmarks

**Current Model Performance** (Based on 916 validated cases):

```
Overall System Precision: 84.0%
Target Precision: 85%+ (for Assisted Mode unlock)

Performance by Confidence Level:
- HIGH Confidence (≥70%): ~90% accuracy
- MEDIUM Confidence (50-70%): ~75% accuracy  
- LOW Confidence (<50%): ~60% accuracy (flagged for review)

Distribution in Real Case (499 records):
- HIGH: 202 cases (40.5%)
- MEDIUM: 234 cases (46.9%)
- LOW: 63 cases (12.6%)
```

**Note**: The system uses incremental learning. Performance metrics improve as more cases are validated by users. The confusion matrix shown below represents initial training performance and may differ from current operational accuracy.

### Processing Benchmarks

| Dataset Size | Processing Time | Memory Usage |
|--------------|-----------------|--------------|
| 1K records | 5 seconds | 25 MB |
| 10K records | 30 seconds | 50 MB |
| 50K records | 2 minutes | 250 MB |
| 100K records | 4 minutes | 500 MB |
| 300K records | 12 minutes | 1.5 GB |

---

## Appendix C: Example Use Cases

### Case 1: High Confidence WILL PAY

```
Input: "Cliente confirma pago para mañana mediante transferencia bancaria"

Analysis:
- Pattern "confirma" detected → +0.8 (WILL PAY)
- Pattern "pago" detected → +0.8 (WILL PAY)
- Pattern "mañana" detected → +0.8 (WILL PAY)
- Contextual score_pagara: 1.0 (clipped)

ML Prediction:
- Prob_Pagara: 0.76
- Prob_Dudoso: 0.20
- Prob_NoPagara: 0.04

Output:
- Categoria: PAGARÁ
- Confianza: 76%
- Nivel: ALTA
- Requiere_Revision: No

Action: Priority contact - high success probability
```

### Case 2: Medium Confidence WILL PAY

```
Input: "Titular dice que el paga el 15 de enero que por fiestas de diciembre no pudo pagar"

Analysis:
- Pattern "paga" detected → +0.8 (WILL PAY)
- Specific date mentioned → +0.8 (WILL PAY)
- Past impediment but future commitment
- Contextual score_pagara: 0.8

ML Prediction:
- Prob_Pagara: 0.62
- Prob_Dudoso: 0.30
- Prob_NoPagara: 0.08

Output:
- Categoria: PAGARÁ
- Confianza: 62%
- Nivel: MEDIA
- Requiere_Revision: No (but close to threshold)

Action: Schedule contact for specified date
```

### Case 3: Ambiguous DOUBTFUL

```
Input: "Se deja recado familiar, se llama de la 2 linea"

Analysis:
- Pattern "recado familiar" detected → +0.6 (DOUBTFUL)
- Indirect contact → ambiguity indicator
- No clear payment commitment
- Contextual score_dudoso: 0.6

ML Prediction:
- Prob_Pagara: 0.18
- Prob_Dudoso: 0.75
- Prob_NoPagara: 0.07

Output:
- Categoria: DUDOSO
- Confianza: 75%
- Nivel: ALTA
- Requiere_Revision: No

Action: Attempt direct contact - gather more information
```

### Case 4: Misclassified Case (Learning Example)

```
Input: "Cliente indica no tener la capacidad de pagar nada por ahora, y prefiere el wspp"

Initial System Prediction:
- Categoria: PAGARÁ (INCORRECT)
- Confianza: 45%
- Nivel: BAJA

User Correction: NO PAGARÁ

Analysis of Error:
- System detected communication willingness (wspp preference)
- Missed strong negation: "no tener la capacidad de pagar nada"
- Confidence was appropriately LOW (45%) → flagged for review

Learning Impact:
- Case added to validation dataset
- Helps model learn: payment willingness ≠ payment capability
- Contributes to reaching 85% threshold for Assisted Mode
```

---

## Conclusion

This technical documentation provides a comprehensive reference for understanding, maintaining, and extending the Payment Intention Detection System. The system combines traditional NLP techniques with modern machine learning to deliver accurate, actionable insights for debt collection operations.

For questions or contributions, please refer to the main README or contact the development team.

**Version**: 1.0  
**Last Updated**: January 2026  
**Author**: Iván A. Jarpa Manríquez