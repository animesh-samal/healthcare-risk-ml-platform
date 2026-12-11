# The Care Risk Platform, Explained

An illustrated, interactive textbook that teaches every technology used in this repository to a curious beginner:
Python, pandas and Parquet, synthetic data, feature engineering, machine-learning fundamentals, XGBoost/LightGBM,
evaluation and calibration, SHAP, MLflow and MLOps, Spark, Databricks and Delta Lake, Streamlit, Kafka and real-time
threat detection, the email classifier, and Git/GitHub. Each chapter covers what the technology is, where it came
from, how this project uses it (with real code and real measured numbers), and curated videos and documentation.

On first visit the reader picks a code depth: **New to code** (line-by-line walk-throughs of every code sample) or
**I write code** (key ideas and design notes). The choice can be changed at any time from the top bar.

## Read it

- **Website:** open `index.html` in a browser. It is one self-contained file and works offline (fonts load from Google
  Fonts when online). To host it, enable GitHub Pages: Settings → Pages → Deploy from a branch → `main`, folder
  `/docs`. The book is then at `https://<user>.github.io/<repository>/book/`.
- **PDF:** `care-risk-platform-explained-beginner.pdf` (with the line-by-line walk-throughs) and
  `care-risk-platform-explained-experienced.pdf`. Interactive demos appear as static snapshots.

## Edit it

```
src/chapters/NN_name.html   one chapter each: a JSON header line, then HTML with @@ shorthands (see build.py)
src/book.css, src/book.js   styles, reading-mode toggle, router and the interactive demos
src/template.html           page shell
src/img/                    screenshots inlined into the page
build.py                    python docs/book/build.py           -> index.html
                            python docs/book/build.py --print   -> also print.html, the layout used for the PDFs
```

The PDFs were rendered from `print.html` with headless Chromium (Playwright `page.pdf`, A4, backgrounds on).

Everything in the book describes synthetic data. Results quoted come from the reports in this repository.
