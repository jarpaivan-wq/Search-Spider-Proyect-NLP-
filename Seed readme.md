# 📊 Synthetic Seed Data - Payment Intention Classification

## Overview

This file (`etiquetas_modelo_semantico.xlsx`) contains **synthetic training data** for the Payment Intention Detection System. It is used for the initial bootstrap process when training the model for the first time.

## ⚠️ Important Note

**This is SYNTHETIC data created for demonstration purposes only.** 

- No real customer data is included
- All examples are artificially generated
- Names, amounts, and situations are fictional
- Designed to represent realistic collection scenarios

## 📋 File Structure

The Excel file contains two columns:

| Column | Description | Example |
|--------|-------------|---------|
| `texto` | Text comment from collection management | "Cliente confirma pago para mañana" |
| `categoria` | Payment intention label | PAGARÁ / DUDOSO / NO PAGARÁ |

## 📊 Dataset Composition

**Total Records:** 105 cases (balanced dataset)

**Distribution:**
- ✅ **PAGARÁ** (WILL PAY): 35 cases (33.3%)
- ⚠️ **DUDOSO** (DOUBTFUL): 35 cases (33.3%)
- ❌ **NO PAGARÁ** (WON'T PAY): 35 cases (33.3%)

## 🎯 Category Definitions

### ✅ PAGARÁ (WILL PAY)
Cases where the customer shows clear payment intention:
- Confirms specific payment date
- Authorizes payment methods
- Commits to immediate action
- Provides concrete payment promises

**Example:**
```
"Cliente confirma pago para mañana mediante transferencia bancaria"
```

### ⚠️ DOUBTFUL (DUDOSO)
Cases with ambiguous or uncertain payment intention:
- Indirect contact (third-party communication)
- Vague commitments without specific dates
- Customer avoids direct conversation
- Unclear or evasive responses

**Example:**
```
"Tercero indica que cliente verá si puede pagar"
```

### ❌ NO PAGARÁ (WON'T PAY)
Cases indicating low/null probability of payment:
- Financial impediments (unemployment, bankruptcy)
- Refuses to acknowledge debt
- Hostile or aggressive attitude
- Declares impossibility to pay

**Example:**
```
"Cliente indica que está cesante y no tiene recursos"
```

## 🔧 Usage

This seed file is automatically loaded during the system's first run:

1. Place `etiquetas_modelo_semantico.xlsx` in the project root directory
2. Run the main script: `python arana_detectora_pago.py`
3. The system will automatically:
   - Detect the seed file
   - Train the initial model
   - Save the trained model (`modelo_pago.pkl`)
   - Save the vectorizer (`vectorizer_pago.pkl`)

## 📝 Customization

To use your own training data:

1. Create an Excel file with the same structure (2 columns)
2. Ensure categories are exactly: `PAGARÁ`, `DUDOSO`, `NO PAGARÁ`
3. Maintain balanced distribution (similar number of cases per category)
4. Minimum recommended: 30+ cases per category (90+ total)
5. Name the file `etiquetas_modelo_semantico.xlsx`

## 🛡️ Data Privacy

- This synthetic dataset contains **no real customer information**
- Safe to share publicly on GitHub
- Does not violate any confidentiality agreements
- Created solely for demonstration and testing purposes

## 📈 Model Performance

When trained on this synthetic seed:
- Initial accuracy: ~85-90% (on seed data)
- Real-world performance: Will vary based on actual data
- Continuous learning: Improves over time with user validation

## 🔄 Continuous Learning

After the initial bootstrap, the system will:
- Collect user validations during operation
- Incrementally improve the model
- Adapt to your specific collection scenarios
- Reach production-ready accuracy (85%+) after sufficient validations

## ⚙️ Technical Details

**Format:** Excel (.xlsx)
**Encoding:** UTF-8
**Required Columns:**
- Column 1: `texto` (string)
- Column 2: `categoria` (string, must be one of 3 predefined categories)

**Quality Guidelines:**
- Text should be representative of real collection comments
- Avoid very short texts (< 5 words)
- Include variety in phrasing and terminology
- Balance positive, neutral, and negative cases

## 📚 References

For more information about the system:
- See [README.md](README.md) for project overview
- See [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md) for technical details
- See [SETUP.md](SETUP.md) for installation instructions

---

**Note:** In a production environment, you would replace this synthetic seed with real, anonymized data from your organization's collection operations. The system is designed to learn continuously and adapt to your specific use case.