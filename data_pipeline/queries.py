import sqlite3
import pandas as pd
import os

# ----------------------------------
# Create Output Folder
# ----------------------------------
os.makedirs("output", exist_ok=True)

# ----------------------------------
# Connect Database
# ----------------------------------
conn = sqlite3.connect("books.db")

print("=" * 60)
print("SQL QUERIES")
print("=" * 60)

# ======================================================
# QUERY 1 : SELECT + WHERE
# ======================================================

query1 = """
SELECT title, rating
FROM books
WHERE rating = 5;
"""

print("\nQUERY 1 : SELECT + WHERE")
print(query1)

df1 = pd.read_sql(query1, conn)
print(df1)

df1.to_csv("output/query1.csv", index=False)

# ======================================================
# QUERY 2 : ORDER BY
# ======================================================

query2 = """
SELECT title, price_inr
FROM books
ORDER BY price_inr DESC;
"""

print("\nQUERY 2 : ORDER BY")
print(query2)

df2 = pd.read_sql(query2, conn)
print(df2)

df2.to_csv("output/query2.csv", index=False)

# ======================================================
# QUERY 3 : LIMIT
# ======================================================

query3 = """
SELECT title, price_gbp
FROM books
LIMIT 10;
"""

print("\nQUERY 3 : LIMIT")
print(query3)

df3 = pd.read_sql(query3, conn)
print(df3)

df3.to_csv("output/query3.csv", index=False)

# ======================================================
# QUERY 4 : DISTINCT
# ======================================================

query4 = """
SELECT DISTINCT rating
FROM books
ORDER BY rating;
"""

print("\nQUERY 4 : DISTINCT")
print(query4)

df4 = pd.read_sql(query4, conn)
print(df4)

df4.to_csv("output/query4.csv", index=False)

# ======================================================
# QUERY 5 : BETWEEN
# ======================================================

query5 = """
SELECT title,
       price_gbp
FROM books
WHERE price_gbp BETWEEN 20 AND 40;
"""

print("\nQUERY 5 : BETWEEN")
print(query5)

df5 = pd.read_sql(query5, conn)
print(df5)

df5.to_csv("output/query5.csv", index=False)

# ======================================================
# QUERY 6 : JOIN
# ======================================================

join_query = """
SELECT
    b.book_id,
    b.title,
    b.rating,
    b.price_inr,
    c.category_name
FROM books b
JOIN categories c
ON b.category_id = c.category_id
ORDER BY
    c.category_name,
    b.rating DESC;
"""

print("\nQUERY 6 : JOIN")
print(join_query)

sql_join_df = pd.read_sql(join_query, conn)
print(sql_join_df)

sql_join_df.to_csv("output/join_sql.csv", index=False)

# ======================================================
# READ SQL USING PANDAS
# ======================================================

print("\n")
print("=" * 60)
print("READ SQL USING PANDAS")
print("=" * 60)

books_df = pd.read_sql("SELECT * FROM books", conn)
categories_df = pd.read_sql("SELECT * FROM categories", conn)

print("\nBooks Table")
print(books_df.head())

print("\nCategories Table")
print(categories_df)

# ======================================================
# JOIN USING pd.merge()
# ======================================================

print("\n")
print("=" * 60)
print("JOIN USING pd.merge()")
print("=" * 60)

merge_df = pd.merge(
    books_df,
    categories_df,
    on="category_id",
    how="inner"
)

merge_df = merge_df[
    [
        "book_id",
        "title",
        "rating",
        "price_inr",
        "category_name"
    ]
]

merge_df = merge_df.sort_values(
    by=["category_name", "rating"],
    ascending=[True, False]
)

print(merge_df)

merge_df.to_csv("output/join_merge.csv", index=False)

# ======================================================
# VERIFY BOTH RESULTS
# ======================================================

print("\n")
print("=" * 60)
print("VERIFY SQL JOIN == PANDAS MERGE")
print("=" * 60)

same = sql_join_df.reset_index(drop=True).equals(
    merge_df.reset_index(drop=True)
)

if same:
    print("SUCCESS")
    print("Both outputs are IDENTICAL.")
else:
    print("Outputs are NOT identical.")

# ======================================================
# SAVE ALL SQL QUERIES
# ======================================================

queries = [
    ("Query 1 - SELECT + WHERE", query1),
    ("Query 2 - ORDER BY", query2),
    ("Query 3 - LIMIT", query3),
    ("Query 4 - DISTINCT", query4),
    ("Query 5 - BETWEEN", query5),
    ("Query 6 - JOIN", join_query)
]

with open("output/queries.sql", "w", encoding="utf-8") as file:
    for name, query in queries:
        file.write(f"-- {name}\n")
        file.write(query.strip())
        file.write("\n\n")

conn.close()

print("\nAll query outputs saved in the 'output' folder.")
print("Finished Successfully.")