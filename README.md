# Customer Segmentation Mining

`customer-segmentation-mining` is a practical data mining project that segments customers by behavior using K-Means clustering.

## Project Goal

Build a simple and reproducible segmentation pipeline on customer data to support marketing and product decisions.

## Dataset

The sample dataset is in `data/customers.csv` and includes:

- `age`
- `annual_income_k` (annual income in thousand units)
- `spending_score` (0-100)

## Tech Stack

- Python
- Pandas
- Scikit-learn (K-Means, StandardScaler)
- Pytest
- Ruff

## Setup

```bash
python -m venv .venv
```

Windows PowerShell:

```bash
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -e .[dev]
```

## Run Segmentation

```bash
py src/segment.py
```

Output file:

- `data/segmented_customers.csv`

## Example Insight

The generated `segment` labels can be profiled to identify:

- high-income / high-spending customers
- low-income / low-spending customers
- mixed behavior groups

## Quality Checks

Lint:

```bash
py -m ruff check .
```

Tests:

```bash
py -m pytest
```

## CI

GitHub Actions workflow runs lint + tests on each push/PR.

## License

MIT
