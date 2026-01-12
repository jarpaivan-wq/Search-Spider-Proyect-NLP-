# 🚀 Setup Guide - Payment Intention Detection System

## Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

## Installation Steps

### 1. Clone the Repository

```bash
git clone https://github.com/jarpaivan-wq/Search-Spider-Project-NLP.git
cd Search-Spider-Project-NLP
```

### 2. Create Virtual Environment (Recommended)

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare Your Data

The system requires a seed file for initial training (if model doesn't exist):

1. Create a file named `etiquetas_modelo_semantico.xlsx` in the project directory
2. The file should contain at least these columns:
   - `texto`: Text comments from collection management
   - `etiqueta`: Label (0=NO PAGARÁ, 1=DUDOSO, 2=PAGARÁ)
3. Minimum 50 examples per category recommended

**Example structure:**
```
| texto                                          | etiqueta |
|------------------------------------------------|----------|
| Cliente confirma pago para mañana              | 2        |
| Tercero indica que verá si puede pagar         | 1        |
| Cliente está cesante, no tiene para pagar      | 0        |
```

**Note**: The repository does NOT include real data files for confidentiality reasons. You must provide your own training data.

### 5. First Run

```bash
python arana_detectora_pago.py
```

On first run, the system will:
- Check for existing model files
- If not found, trigger automatic bootstrap using your seed file
- Train initial model
- Save model files for future use

## Directory Structure After Setup

```
Search-Spider-Project-NLP/
│
├── arana_detectora_pago.py           # Main script
├── modulo_aprendizaje_pago.py        # Learning module
├── etiquetas_modelo_semantico.xlsx   # Your seed data (you create this)
│
├── modelo_pago.pkl                   # Trained model (auto-generated)
├── vectorizer_pago.pkl               # Vectorizer (auto-generated)
│
├── validaciones/                     # Learning data (auto-created)
│   ├── validaciones_usuario.xlsx
│   └── metricas_sistema.xlsx
│
├── requirements.txt                  # Dependencies
├── .gitignore                        # Git ignore rules
├── README.md                         # Main documentation
├── TECHNICAL_DOCUMENTATION.md        # Technical details
└── SETUP.md                          # This file
```

## Configuration

### Default Working Directory

The system uses the current directory as base path. If you need to change it:

Edit `arana_detectora_pago.py`:
```python
# Line ~96
self.ruta_base = os.path.dirname(os.path.abspath(__file__))
```

### Memory Optimization

For large datasets (>100K records), adjust batch size in the script:
```python
# Line ~870 (approximately)
batch_size = 10000  # Reduce to 5000 if you have memory issues
```

## Troubleshooting

### "Module not found" error
```bash
# Ensure you're in the virtual environment and dependencies are installed
pip install -r requirements.txt
```

### "Model file not found" error
- Ensure `etiquetas_modelo_semantico.xlsx` exists in the project directory
- The system will create the model automatically on first run

### "Memory Error"
- Reduce batch size for processing
- Close other applications
- Process smaller chunks of data

### "Excel engine error"
```bash
# Install both Excel engines
pip install openpyxl xlrd
```

## Usage Example

1. Place your Excel file with collection comments in an accessible location
2. Run the script: `python arana_detectora_pago.py`
3. Follow the interactive prompts:
   - Select your Excel file
   - Choose the sheet with data
   - Select the text column
   - Optionally filter already-paid cases
   - Configure output options
4. Review results and validate cases for continuous learning

## Data Privacy

- The `.gitignore` file is configured to exclude all data files (`.xlsx`, `.csv`)
- Model files (`.pkl`) are also excluded from version control
- Never commit real customer data to GitHub
- Use anonymized or synthetic data for examples

## Support

For issues or questions:
- Check the [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md)
- Review the [README.md](README.md)
- Open an issue on GitHub

## License

This project is licensed under the MIT License.