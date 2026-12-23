# panorama

## Install

### With uv

```
uv sync
```

### With pip

```
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead.

## Run

With uv:

```
uv run streamlit run app.py
```

With pip:

```
streamlit run app.py
```
