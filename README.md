# HousingQA

Automated question answering system for housing statutes using LLM-generated Prolog programs. This system translates legal statutes into Prolog modules and uses large language models to generate Prolog programs that answer questions about housing regulations.

## Prerequisites

- **Python 3.11+** - Required for running the scripts
- **SWI-Prolog** - Required for Prolog program execution and validation
- **uv** - Modern Python package manager (installation instructions below)
- **OpenAI API Key** - Required for LLM calls

## Installation

### 1. Install uv (Python Package Manager)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Or on Windows:
```powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Clone the Repository

```bash
git clone <repository-url>
cd housing_qa
```

### 3. Install Dependencies

```bash
# Create virtual environment and install dependencies
uv sync
```

This will:
- Create a virtual environment in `.venv/`
- Install all required dependencies (openai, python-dotenv)
- Lock dependency versions for reproducibility

### 4. Activate Virtual Environment

```bash
# On Linux/Mac
source .venv/bin/activate

# On Windows
.venv\Scripts\activate
```

### 5. Set Up Environment Variables

Create a `.env` file in the project root:

```bash
OPENAI_API_KEY=your_api_key_here
```

### 6. Download Large Data Files

**IMPORTANT**: The `statutes.tsv` file (3.2 GB) is too large for GitHub and must be downloaded separately.

1. Download `statutes.tsv` from: https://huggingface.co/datasets/reglab/housing_qa/blob/main/data/statutes.tsv.zip
2. Place it in the `data/` directory:
   ```bash
   # After downloading statutes.tsv
   mv /path/to/downloaded/statutes.tsv data/
   ```

The repository includes these data files:
- `data/questions.json` - Question dataset
- `data/questions_aux.json` - Auxiliary questions
- `data/statutes_used.tsv` - Subset of statutes

You must download this separately!
- `data/statutes.tsv` - Full statute dataset

### 7. Verify Installation

```bash
# Check Python version
python --version  # Should be 3.11+

# Check SWI-Prolog installation
swipl --version

# Verify dependencies
uv pip list
```

## Usage

### Running Locally

Generate and validate Prolog programs for questions:

```bash
python run_housingqa.py [options]
```

Common options:
- Specify model, question IDs, output directories, etc.
- See script for full argument list: `python run_housingqa.py --help`