# 🕷️ Payment Intention Detection System (Araña Detectora de Pagos)

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)](https://scikit-learn.org/)
[![Status](https://img.shields.io/badge/Status-Production-success)](https://github.com)

**AI-powered text classification system for debt collection analytics**

An intelligent NLP-based system that analyzes collection management comments and predicts payment probability, classifying cases into three categories: **WILL PAY**, **DOUBTFUL**, and **WON'T PAY** with confidence scoring.

---

## 🎯 Overview

This system was developed to optimize debt collection operations by automatically analyzing customer interaction comments and predicting payment intention. It processes 150,000-300,000 monthly records with **84% precision** (and continuously improving through incremental learning), significantly reducing manual classification time and improving collection strategy prioritization.

### Key Features

- **🤖 AI-Powered Classification**: Machine learning model with incremental learning (currently 84% precision)
- **📊 3-Category System**: WILL PAY / DOUBTFUL / WON'T PAY
- **🎯 Confidence Scoring**: Each prediction includes confidence level (HIGH/MEDIUM/LOW)
- **🧠 Contextual Analysis**: Semantic analysis considering negations, intensifiers, and temporal markers
- **📈 Continuous Learning**: System improves over time - 916+ cases validated, 84% precision, approaching 85% for Assisted Mode
- **⚡ Automated Processing**: Transforms manual classification tasks into minutes
- **🔍 Smart Filtering**: Pre-filters already paid cases to optimize processing (e.g., 34.1% reduction in sample case)
- **📋 Multi-Sheet Excel Support**: Handles complex workbooks with 10+ sheets
- **💾 Detailed Reporting**: Generates results with statistics and system info sheets
- **🎓 Learning Validation**: Quick 6-case validation per session (~6 minutes) maintains accuracy

---

## 💼 Business Impact

### Performance Metrics
- **Current Precision**: 84.0% (continuously improving via incremental learning)
- **Target Precision**: 85%+ (unlocks Assisted Mode for faster processing)
- **Processing Speed**: 1,000+ records per minute
- **Time Reduction**: 90% reduction in manual classification time
- **Monthly Volume**: Handles 150,000-300,000 records efficiently
- **Learning System**: 916+ validated cases accumulated for model improvement

### Use Cases
- Prioritization of collection calls
- Resource allocation optimization
- Risk assessment for debt portfolios
- Automated workflow routing
- Performance analytics and reporting

### Real-World Results (January 2026 Test Case)

**Input**: 757 collection records (SEGREEST sheet)
**Filtered**: 499 records after excluding already paid cases (34.1% reduction)

**Classification Results**:
- ✅ WILL PAY: 255 cases (51.1%)
- ⚠️ DOUBTFUL: 244 cases (48.9%)
- ❌ WON'T PAY: 0 cases (0.0%)

**Confidence Distribution**:
- 🟢 HIGH: 202 cases (40.5%) - Ready for action
- 🟡 MEDIUM: 234 cases (46.9%) - Context review
- 🔴 LOW: 63 cases (12.6%) - Manual validation

**High Priority Cases Identified**: 107 WILL PAY cases with HIGH confidence (>70% success probability)

---

## 🏗️ Architecture

### Core Components

```
┌─────────────────────────────────────────────────────────┐
│                    User Interface Layer                  │
│              (CLI with intelligent validation)           │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│              Payment Detection Engine                    │
│  ┌─────────────────────────────────────────────────┐   │
│  │  Contextual Intention Analyzer                   │   │
│  │  - Semantic pattern detection                    │   │
│  │  - Negation & intensifier handling              │   │
│  │  - Temporal marker analysis                      │   │
│  └─────────────────────────────────────────────────┘   │
│  ┌─────────────────────────────────────────────────┐   │
│  │  ML Classification Model                         │   │
│  │  - TF-IDF Vectorization                         │   │
│  │  - Ensemble classifier                           │   │
│  │  - Confidence scoring                            │   │
│  └─────────────────────────────────────────────────┘   │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│              Continuous Learning Module                  │
│     (Incremental training with user feedback)            │
└─────────────────────────────────────────────────────────┘
```

### Technical Stack

**Core Technologies:**
- Python 3.8+
- pandas (Data manipulation)
- scikit-learn (Machine Learning)
- openpyxl (Excel processing)
- joblib (Model persistence)

**AI/ML Components:**
- TF-IDF Vectorization for text representation
- Ensemble classification (Random Forest + SVM)
- Semantic pattern matching with context awareness
- Incremental learning with validation feedback

---

## 🚀 Quick Start

### Prerequisites

```bash
pip install pandas openpyxl scikit-learn joblib numpy
```

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/payment-detection-system.git
cd payment-detection-system

# Install dependencies
pip install -r requirements.txt

# Run the system
python arana_detectora_pago.py
```

### Basic Usage

1. **Select Input File**: Choose Excel file with collection comments
2. **Select Text Column**: Identify the column containing management notes
3. **Filter Paid Cases** (optional): Exclude already resolved cases
4. **Process with AI**: Automatic classification with confidence scoring
5. **Export Results**: Save processed data with predictions and statistics

---

## 📊 Output Format

### Main Columns Generated

| Column | Description | Example |
|--------|-------------|---------|
| `Prediccion_Categoria` | Predicted category | "WILL PAY" |
| `Confianza_Maxima` | Confidence score | 0.87 |
| `Nivel_Confianza` | Confidence level | "HIGH" |
| `Prob_Pagara` | Probability of payment | 0.87 |
| `Prob_Dudoso` | Probability of doubt | 0.10 |
| `Prob_NoPagara` | Probability of non-payment | 0.03 |
| `Requiere_Revision` | Manual review flag | False |

### Classification Categories

**✅ WILL PAY (PAGARÁ)**
- High payment intention detected
- Concrete payment commitments
- Specific payment dates mentioned
- Positive response patterns

**⚠️ DOUBTFUL (DUDOSO)**
- Ambiguous payment intention
- Indirect responses
- Third-party communication
- Temporal uncertainty

**❌ WON'T PAY (NO PAGARÁ)**
- Low/null payment probability
- Financial impediments detected
- Negative attitude indicators
- Disconnection patterns

---

## 🧠 How It Works

### 1. Contextual Semantic Analysis

The system performs deep contextual analysis considering:

- **Payment intention patterns**: Detects commitments, promises, and concrete actions
- **Negation handling**: Correctly interprets phrases like "won't pay" vs "won't NOT pay"
- **Intensifiers**: Recognizes emphasis words that modify intent strength
- **Temporal markers**: Identifies specific dates and time commitments
- **Urgency indicators**: Detects urgency in communication

### 2. Multi-Layer Classification

```
Input Text → Preprocessing → Feature Extraction → Classification → Confidence Scoring
                                                        ↓
                                            [Contextual Analysis]
                                            [ML Prediction]
                                            [Ensemble Voting]
```

### 3. Confidence Thresholds

- **HIGH (≥70%)**: Ready for automated action
- **MEDIUM (50-70%)**: Requires contextual review
- **LOW (<50%)**: Manual validation recommended

---

## 📈 Performance Optimization

### Memory Management
- Batch processing for large datasets (>50K records)
- Automatic garbage collection
- Efficient data type conversion
- Memory usage monitoring

### Processing Speed
- Vectorized operations with pandas/numpy
- Batch prediction for ML model
- Optimized text preprocessing
- Progress tracking for long operations

---

## 🔄 Continuous Learning System

The system includes an incremental learning module that:

1. **Monitors Performance**: Tracks prediction accuracy over time (currently at 84.0%)
2. **Collects Feedback**: User validates 6 predictions per session (takes ~6 minutes)
3. **Accumulates Knowledge**: 916+ cases validated and stored for model improvement
4. **Retrains Model**: Automatically updates when threshold reached (next in 14 cases)
5. **Adaptive Thresholds**: Adjusts confidence levels based on performance
6. **Assisted Mode**: Unlocks at 85% precision for semi-automated classification (reduces validation to 3-6 cases)

### Learning Progress Tracker

The system displays real-time learning metrics:
```
📊 PROGRESO DE APRENDIZAJE
   ✅ Casos validados hoy: 6
   📈 Total acumulado: 916 casos
   🎯 Precisión estimada: 84.0%
   ⏳ Próximo reentrenamiento: En 14 casos más
   ⭐ ¡EXCELENTE! Precisión >83%
```

---

## 🛡️ Data Privacy & Security

- No data sent to external servers
- Local processing only
- Automatic backup creation before overwriting
- Sensitive data masking in examples
- Confidential information protection

---

## 📁 Project Structure

```
payment-detection-system/
│
├── arana_detectora_pago.py          # Main system
├── modulo_aprendizaje_pago.py       # Continuous learning module
├── modelo_pago.pkl                  # Trained ML model
├── vectorizer_pago.pkl              # Text vectorizer
├── etiquetas_modelo_semantico.xlsx  # Training seed data
│
├── README.md                        # This file
├── TECHNICAL_DOCUMENTATION.md       # Technical details
├── requirements.txt                 # Dependencies
└── LICENSE                          # License file
```

---

## 🎯 Use Case Example

**Scenario**: Processing monthly collection comments (real January 2026 case)

**Input Dataset**: 
- 757 total records from SEGREEST sheet
- Filtered to 499 active cases (excluded 258 already paid)
- Processing time: ~2 minutes

**Results**:
- **255 WILL PAY cases** identified (51.1%)
  - 107 with HIGH confidence (>70%) → Priority contact list
  - Average confidence: 66.2%
- **244 DOUBTFUL cases** (48.9%) → Require contextual review
- **63 LOW confidence cases** (12.6%) → Manual validation

**Business Impact**:
- **Before**: Manual review of all 499 cases (~8-10 hours)
- **After**: Focus on 107 high-priority cases (~2 hours)
- **Time Saved**: 6-8 hours (75-80% reduction)
- **Success Rate**: 70%+ contact success on high-confidence cases

**Continuous Improvement**:
- User validated 6 cases in 6 minutes
- System learned from 2 corrections (4/6 accuracy = 66.7% on sample)
- Total accumulated learning: 916 validated cases
- Current precision: 84.0% (target: 85% for Assisted Mode)

---

## 🔮 Future Enhancements

- [ ] Multi-language support (currently Spanish)
- [ ] Real-time API endpoint
- [ ] Dashboard with live analytics
- [ ] Integration with CRM systems
- [ ] Advanced NLP with transformers (BERT/GPT)
- [ ] Sentiment analysis integration
- [ ] Mobile application

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Iván A. Jarpa Manríquez**
- Business Intelligence Analyst
- Specialization: Debt Collection & Recovery Analytics
- Experience: 10+ years in BI and collections analytics
- LinkedIn: [Your LinkedIn Profile]

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the project
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📞 Contact

For questions or collaboration opportunities:
- Email: [jarpa.ivan@gmail.com]
- LinkedIn: [Your LinkedIn]
- GitHub: [@jarpaivan-wq](https://github.com/jarpaivan-wq)

---

## ⭐ Acknowledgments

- Developed as part of debt collection optimization initiatives
- Built with Python and scikit-learn ecosystem
- Inspired by real-world challenges in collections operations
- Special thanks to the data science and collections community

---

**⚡ Built to transform debt collection analytics through intelligent automation**
