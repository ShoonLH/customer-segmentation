# Customer Segmentation

A machine learning coursework project that groups mall customers by shopping characteristics and presents segment-based marketing recommendations in an interactive Flask dashboard.

## Features

- Exploratory data analysis of 200 customer records
- K-means clustering using age, annual income, and spending score
- Five customer segments with recommended offers
- Interactive visualizations and a customer classification form
- Reproducible Python analysis, Jupyter notebook, and CSV results

## Technologies

Python 3 (verified with 3.12.5), pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Plotly, and Flask.

## Run locally

From this project directory, create a virtual environment and install the pinned dependencies used in verification.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m flask --app app run
```

On Windows PowerShell, use these commands from the project directory instead.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m flask --app app run
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000), select **Open customer analysis**, and submit age 19, annual income 15 thousand, and spending score 39 to try a sample classification.

## Reproduce the analysis

From the project directory with the environment active, run the analysis.

```sh
python analysis/customer_segmentation_using_ml.py
```

For a headless run on macOS or Linux:

```sh
MPLBACKEND=Agg python analysis/customer_segmentation_using_ml.py
```

The script loads `data/Mall_Customers.csv`, displays plots, and replaces `results/Mall_Customer_Segmentation_Results.csv` regardless of the terminal’s working directory.

## Project structure

```text
customer-segmentation/
├── app.py
├── requirements.txt
├── analysis/
├── data/
├── notebooks/
├── results/
└── README.md
```

| File | Purpose |
| --- | --- |
| [app.py](app.py) | Flask dashboard and classifier |
| [customer_segmentation_using_ml.py](analysis/customer_segmentation_using_ml.py) | Data analysis and clustering |
| [Customer_Segmentation_using_ML.ipynb](notebooks/Customer_Segmentation_using_ML.ipynb) | Analysis notebook |
| [Mall_Customers.csv](data/Mall_Customers.csv) | Input dataset |
| [Mall_Customer_Segmentation_Results.csv](results/Mall_Customer_Segmentation_Results.csv) | Saved segments and recommendations |
| [requirements.txt](requirements.txt) | Python dependencies |

### Notebook

Open [the Jupyter notebook](notebooks/Customer_Segmentation_using_ML.ipynb) from a Jupyter-compatible environment with the analysis dependencies installed. The dataset-loading cell supports running from the project root or the notebooks directory.

## Verification

The analysis reproduced all 200 saved records. The Flask form was tested against each customer record, with all 200 segment and offer predictions matching the saved results. This demonstrates consistency with the supplied data and model settings. The pinned dependencies and all 200 predictions were verified again in a clean project copy. After the folder reorganization, the analysis also reproduced the results from a different working directory, and the notebook dataset cell loaded correctly from both the project root and `notebooks/`.

## Repository

The checked-in dataset contains sample customer IDs and shopping characteristics. It contains no customer names or contact details. Keep the virtual environment, Python caches and private datasets out of Git. Review the dataset’s original redistribution terms before public publication.
