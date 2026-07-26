import requests
from bs4 import BeautifulSoup
import pandas as pd

BASE_URL = "https://books.toscrape.com/"
RATE = 105.50  # 1 GBP = 105.50 INR

# Categories to scrape
CATEGORIES = {
    "Travel": "catalogue/category/books/travel_2/index.html",
    "Mystery": "catalogue/category/books/mystery_3/index.html",
    "Historical Fiction": "catalogue/category/books/historical-fiction_4/index.html"
}

# Rating mapping
rating_map = {
    "One": 1,
    "Two": 2,
    "Three": 3,
    "Four": 4,
    "Five": 5
}

books = []

# -------------------------------
# Scrape Data
# -------------------------------

for category_name, category_url in CATEGORIES.items():

    next_page = BASE_URL + category_url

    while next_page:

        print("Scraping:", next_page)

        response = requests.get(next_page)

        if response.status_code != 200:
            print("Failed to open:", next_page)
            break

        # Fix encoding issue
        response.encoding = "utf-8"

        soup = BeautifulSoup(response.text, "html.parser")

        all_books = soup.find_all("article", class_="product_pod")

        for book in all_books:

            # Title
            title = book.h3.a["title"].strip()

            # Price
            price = book.find("p", class_="price_color").get_text(strip=True)

            # Rating
            star_rating = book.find("p")["class"][1]

            # Availability
            availability = book.find(
                "p",
                class_="instock availability"
            ).get_text(strip=True)

            books.append({
                "title": title,
                "price": price,
                "star_rating": star_rating,
                "availability": availability,
                "category": category_name
            })

        # Next page
        next_button = soup.find("li", class_="next")

        if next_button:

            next_href = next_button.a["href"]

            if "index.html" in next_page:
                next_page = next_page.replace(
                    "index.html",
                    next_href
                )
            else:
                next_page = next_page.rsplit("/", 1)[0] + "/" + next_href

        else:
            next_page = None

# -------------------------------
# Create DataFrame
# -------------------------------

df = pd.DataFrame(books)

print("\nTotal Books Scraped:", len(df))

# -------------------------------
# Data Cleaning
# -------------------------------

# Extract only numeric value from price
df["price_gbp"] = (
    df["price"]
    .str.extract(r"(\d+\.\d+)", expand=False)
)

df["price_gbp"] = pd.to_numeric(
    df["price_gbp"],
    errors="coerce"
)

# Rating text → Integer
df["rating"] = df["star_rating"].map(rating_map)

# Availability → Boolean
df["in_stock"] = df["availability"].str.contains(
    "In stock",
    case=False
)

# Handle missing numeric values using median
if df["price_gbp"].isna().any():
    df["price_gbp"] = df["price_gbp"].fillna(df["price_gbp"].median())

if df["rating"].isna().any():
    df["rating"] = df["rating"].fillna(int(df["rating"].median()))

# Drop rows with missing text fields
df = df.dropna(
    subset=[
        "title",
        "category",
        "availability"
    ]
)

# Convert GBP to INR
df["price_inr"] = (df["price_gbp"] * RATE).round(2)

# Keep required columns
final_df = df[
    [
        "title",
        "price_gbp",
        "price_inr",
        "rating",
        "in_stock",
        "category"
    ]
]

# Save CSV
final_df.to_csv("books.csv", index=False)

print("\nCSV Created Successfully")
print(final_df.head())

print("\nData Types")
print(final_df.dtypes)

print("\nTotal Clean Records:", len(final_df))