# Repeat Purchase Prediction

Final project for COMP6140001 Data Mining (class LB02), BINUS University.

We predict whether an existing customer of an online shop will buy again within the next 30 days, using only what they bought in the last 90 days. Customers are then sorted into three tiers (Loyal, Promising and Occasional) so a shop can decide who to contact and how.

## Data

UCI Online Retail dataset (Chen, 2015), licensed CC BY 4.0: transactions of a UK online gift shop from December 2010 to December 2011.
https://archive.ics.uci.edu/dataset/352/online+retail

## Method in short

- Clean the transactions (remove cancellations, returns, non-product lines and rows without a customer ID).
- Build monthly snapshots. For each customer, features come from the 90 days before the snapshot date (recency, frequency, spend, and so on), and the label is whether they bought in the 30 days after it.
- Split by time: March to September 2011 for training, October 2011 for tuning, November 2011 for the final test.
- Compare Logistic Regression, LDA, Gaussian Naive Bayes, Decision Tree and Random Forest against two baselines, using average precision and Lift@10%.

Random Forest was the best model: average precision 0.688 on the test month, and a lift of 2.01 for the top 10% of customers.

## Folders

- `code/` contains the pipeline (`src/`), the unit tests and a notebook walkthrough.
- `app/` contains the Streamlit demo app and the trained models it uses.

## Running it

Install the packages:

```bash
pip install -r code/requirements.txt
```

Download the dataset into `data/`:

```bash
python code/download_data.py
```

Run the full pipeline (results go to `results/`):

```bash
python code/run_all.py
```

Run the tests:

```bash
pytest code/tests
```

## Demo app

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

The app scores customers with the trained model, groups them into tiers and suggests an action for each customer. You can use the bundled sample data or upload your own transactions file with the same columns as the UCI dataset.

## Team

- Alexsandro (2802442026)
- Edward Dior Tjandy (2802517046)
- Nathanael Joshua Soesapto (2802394310)
- Nicholas Lowell Johannes (2802401676)
- Timothy Dhanev Hasian Hutabarat (2802441950)
- Muhammad Rasya Adel Fachrezi (2802547824)
