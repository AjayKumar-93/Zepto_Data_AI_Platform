# Data Pipeline Module

## Project Overview

This module demonstrates an end-to-end data engineering pipeline using Python. The pipeline scrapes book data from the public website https://books.toscrape.com, cleans and transforms the data, converts prices from GBP to INR using a fixed conversion rate, stores the cleaned data in a normalized SQLite database, and performs SQL and Pandas queries for analysis.

---

# Data Source

Website:

https://books.toscrape.com

This website is designed for web scraping practice and does not require any login or API key.

---

# Technologies Used

- Python
- Requests
- BeautifulSoup
- Pandas
- SQLite3

---

# Project Structure

```
data_pipeline/
│
├── scraper.py
├── database.py
├── queries.py
├── books.csv
├── books.db
├── query1.csv
├── query2.csv
├── query3.csv
├── query4.csv
├── query5.csv
├── join_sql.csv
├── join_merge.csv
├── requirements.txt
└── README.md
```

---

# Installation

Clone the repository.

Install the required libraries.

```bash
pip install -r requirements.txt
```

---

# How to Run

### Step 1

Run the scraper.

```bash
python scraper.py
```

This creates

- books.csv

---

### Step 2

Create the SQLite database.

```bash
python database.py
```

This creates

- books.db

---

### Step 3

Execute SQL queries.

```bash
python queries.py
```

This generates

- query1.csv
- query2.csv
- query3.csv
- query4.csv
- query5.csv
- join_sql.csv
- join_merge.csv

---

# Data Cleaning

The following cleaning operations are performed.

### Price

- Removed the £ currency symbol.
- Converted price to float.
- Stored in the column **price_gbp**.

### Rating

Converted text ratings into integers.

| Text | Integer |
|------|---------|
| One | 1 |
| Two | 2 |
| Three | 3 |
| Four | 4 |
| Five | 5 |

Stored in the column **rating**.

### Availability

Availability text is converted into a Boolean value.

- True = In Stock
- False = Out of Stock

Stored in the column **in_stock**.

### Missing Values

Numeric parsing failures are handled using **median imputation**.

Rows with missing text values (such as title or category) are removed because those values cannot be reliably inferred.

---

# Currency Conversion

The project uses the required fixed conversion rate.

**1 GBP = 105.50 INR**

No external API is used because the assignment specifies a fixed baseline conversion rate.

Formula:

```
price_inr = price_gbp × 105.50
```

---

# Database Design

The database contains two normalized tables.

## Categories

| Column | Type |
|---------|------|
| category_id | INTEGER PRIMARY KEY |
| category_name | TEXT UNIQUE |

## Books

| Column | Type |
|---------|------|
| book_id | INTEGER PRIMARY KEY |
| title | TEXT |
| price_gbp | REAL |
| price_inr | REAL |
| rating | INTEGER |
| in_stock | INTEGER |
| category_id | INTEGER |

Foreign Key

```
books.category_id
```

references

```
categories.category_id
```

---

# SQL Queries Implemented

The following SQL operations are demonstrated.

- SELECT with WHERE
- ORDER BY
- LIMIT
- DISTINCT
- BETWEEN
- INNER JOIN

---

# Pandas Operations

The project demonstrates

- pd.read_sql()
- pd.merge()

The JOIN query executed using SQL is reproduced using Pandas merge, and both outputs are verified to be identical.

---

# Output Files

Generated files include

- books.csv
- books.db
- query1.csv
- query2.csv
- query3.csv
- query4.csv
- query5.csv
- join_sql.csv
- join_merge.csv

---

# Design Decisions

- Used Requests and BeautifulSoup for web scraping.
- Used Pandas for data cleaning and transformation.
- Used SQLite as the relational database.
- Designed a normalized database with a Primary Key and Foreign Key relationship.
- Used median imputation for numeric parsing failures.
- Used a fixed GBP to INR conversion rate as required.
- Used SQL and Pandas to demonstrate equivalent data retrieval methods.

---

# Author

AI & ML Capstone Project

Module 1 – Data Pipeline