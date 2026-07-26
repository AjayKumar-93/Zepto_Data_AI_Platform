-- Query 1 - SELECT + WHERE
SELECT title, rating
FROM books
WHERE rating = 5;

-- Query 2 - ORDER BY
SELECT title, price_inr
FROM books
ORDER BY price_inr DESC;

-- Query 3 - LIMIT
SELECT title, price_gbp
FROM books
LIMIT 10;

-- Query 4 - DISTINCT
SELECT DISTINCT rating
FROM books
ORDER BY rating;

-- Query 5 - BETWEEN
SELECT title,
       price_gbp
FROM books
WHERE price_gbp BETWEEN 20 AND 40;

-- Query 6 - JOIN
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

