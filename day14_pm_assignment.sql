-- =============================================================
-- Day 14 PM Session -- SQL Advanced Assignment
-- Subqueries, Window Functions & CTEs
-- PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar
-- =============================================================

-- ---------------------------------------------------------------
-- SETUP: Sample tables used across all parts
-- ---------------------------------------------------------------

CREATE TABLE IF NOT EXISTS categories (
    category_id   SERIAL PRIMARY KEY,
    category_name VARCHAR(50)
);

CREATE TABLE IF NOT EXISTS products (
    product_id    SERIAL PRIMARY KEY,
    product_name  VARCHAR(100),
    category_id   INT REFERENCES categories(category_id)
);

CREATE TABLE IF NOT EXISTS orders (
    order_id      SERIAL PRIMARY KEY,
    product_id    INT REFERENCES products(product_id),
    customer_id   INT,
    city          VARCHAR(50),
    order_date    DATE,
    revenue       NUMERIC(10, 2)
);

CREATE TABLE IF NOT EXISTS transactions (
    transaction_id   SERIAL PRIMARY KEY,
    user_id          INT,
    transaction_date DATE,
    amount           NUMERIC(10, 2)
);

INSERT INTO categories (category_name) VALUES
    ('Electronics'), ('Clothing'), ('Books'), ('Home & Kitchen');

INSERT INTO products (product_name, category_id) VALUES
    ('Laptop',         1),
    ('Smartphone',     1),
    ('T-Shirt',        2),
    ('Jeans',          2),
    ('Python Book',    3),
    ('SQL Book',       3),
    ('Mixer Grinder',  4),
    ('Air Fryer',      4);

INSERT INTO orders (product_id, customer_id, city, order_date, revenue) VALUES
    (1, 101, 'Mumbai',    '2024-01-05', 75000),
    (2, 102, 'Mumbai',    '2024-01-12', 30000),
    (3, 103, 'Delhi',     '2024-01-18', 1500),
    (4, 104, 'Delhi',     '2024-01-25', 2800),
    (1, 105, 'Bangalore', '2024-02-03', 80000),
    (5, 101, 'Mumbai',    '2024-02-08', 500),
    (6, 106, 'Bangalore', '2024-02-14', 450),
    (2, 107, 'Chennai',   '2024-02-20', 28000),
    (7, 108, 'Chennai',   '2024-02-27', 4500),
    (8, 102, 'Mumbai',    '2024-03-04', 6500),
    (1, 109, 'Delhi',     '2024-03-10', 72000),
    (3, 110, 'Bangalore', '2024-03-15', 1800),
    (4, 103, 'Delhi',     '2024-03-22', 3200),
    (2, 111, 'Chennai',   '2024-03-28', 31000),
    (5, 104, 'Mumbai',    '2024-04-05', 600),
    (6, 105, 'Bangalore', '2024-04-11', 480),
    (7, 106, 'Chennai',   '2024-04-18', 4800),
    (8, 107, 'Mumbai',    '2024-04-24', 7200),
    (1, 108, 'Delhi',     '2024-05-02', 78000),
    (2, 109, 'Bangalore', '2024-05-09', 29000);

INSERT INTO transactions (user_id, transaction_date, amount) VALUES
    (1, '2024-01-10', 1500),
    (1, '2024-02-14', 2300),
    (1, '2024-03-05', 1800),
    (1, '2024-04-20', 900),
    (2, '2024-01-05', 500),
    (2, '2024-03-18', 700),
    (3, '2024-02-10', 1200),
    (3, '2024-03-22', 1500),
    (3, '2024-04-11', 800),
    (4, '2024-01-25', 2000),
    (4, '2024-02-28', 1800),
    (4, '2024-03-30', 2200),
    (4, '2024-04-15', 1600),
    (5, '2024-02-07', 300),
    (5, '2024-04-19', 500);

-- Employees table reused from AM session (recreated here for standalone use)
CREATE TABLE IF NOT EXISTS departments_pm (
    department_id   SERIAL PRIMARY KEY,
    department_name VARCHAR(100),
    budget          NUMERIC(12, 2)
);

CREATE TABLE IF NOT EXISTS employees_pm (
    emp_id          SERIAL PRIMARY KEY,
    first_name      VARCHAR(50),
    last_name       VARCHAR(50),
    department       VARCHAR(50),
    department_id   INT REFERENCES departments_pm(department_id),
    salary          NUMERIC(10, 2),
    hire_date       DATE
);

INSERT INTO departments_pm (department_name, budget) VALUES
    ('Engineering', 500000),
    ('Marketing',   200000),
    ('HR',          150000),
    ('Finance',     300000),
    ('Operations',  250000);

INSERT INTO employees_pm (first_name, last_name, department, department_id, salary, hire_date) VALUES
    ('Arjun',  'Sharma',  'Engineering', 1, 95000, '2019-03-15'),
    ('Priya',  'Patel',   'Engineering', 1, 88000, '2020-06-01'),
    ('Deepak', 'Kumar',   'Engineering', 1, 91000, '2018-08-20'),
    ('Kartik', 'Bansal',  'Engineering', 1, 84000, '2021-04-22'),
    ('Rahul',  'Mehta',   'Marketing',   2, 72000, '2021-01-10'),
    ('Sneha',  'Desai',   'Marketing',   2, 65000, '2021-07-20'),
    ('Pooja',  'Verma',   'Marketing',   2, 69000, '2022-08-15'),
    ('Vikram', 'Nair',    'HR',          3, 55000, '2022-02-14'),
    ('Meera',  'Iyer',    'HR',          3, 52000, '2023-01-05'),
    ('Anjali', 'Singh',   'Finance',     4, 80000, '2020-11-01'),
    ('Rohan',  'Gupta',   'Finance',     4, 74000, '2021-09-15'),
    ('Nisha',  'Reddy',   'Finance',     4, 77000, '2019-09-30'),
    ('Kavita', 'Joshi',   'Operations',  5, 60000, '2022-05-10'),
    ('Sanjay', 'Rao',     'Operations',  5, 67000, '2020-12-01'),
    ('Amit',   'Tiwari',  'Operations',  5, 63000, '2023-03-17');


-- =============================================================
-- PART A: Concept Application
-- =============================================================

-- A1: Running Total -- cumulative revenue per product category ordered by date
SELECT
    c.category_name,
    o.order_date,
    o.revenue,
    SUM(o.revenue) OVER (
        PARTITION BY c.category_id
        ORDER BY o.order_date
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS cumulative_revenue
FROM orders AS o
INNER JOIN products AS p ON o.product_id = p.product_id
INNER JOIN categories AS c ON p.category_id = c.category_id
ORDER BY c.category_name, o.order_date;


-- A2: Top-3 customers by revenue per city using ROW_NUMBER()
WITH customer_city_revenue AS (
    SELECT
        city,
        customer_id,
        SUM(revenue) AS total_revenue
    FROM orders
    GROUP BY city, customer_id
),
ranked AS (
    SELECT
        city,
        customer_id,
        total_revenue,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY total_revenue DESC
        ) AS rn
    FROM customer_city_revenue
)
SELECT city, customer_id, total_revenue, rn AS rank
FROM ranked
WHERE rn <= 3
ORDER BY city, rn;


-- A3: Month-over-month revenue change % using LAG; flag months with < -5% change
WITH monthly_revenue AS (
    SELECT
        TO_CHAR(order_date, 'YYYY-MM')          AS month,
        SUM(revenue)                             AS total_revenue
    FROM orders
    GROUP BY TO_CHAR(order_date, 'YYYY-MM')
),
mom_calc AS (
    SELECT
        month,
        total_revenue,
        LAG(total_revenue) OVER (ORDER BY month)  AS prev_revenue
    FROM monthly_revenue
)
SELECT
    month,
    total_revenue,
    prev_revenue,
    ROUND(
        (total_revenue - prev_revenue) * 100.0 / NULLIF(prev_revenue, 0),
        2
    )                                             AS mom_change_pct,
    CASE
        WHEN (total_revenue - prev_revenue) * 100.0 / NULLIF(prev_revenue, 0) < -5
        THEN 'FLAG: Drop > 5%'
        ELSE 'OK'
    END                                           AS status
FROM mom_calc
ORDER BY month;


-- A4: Multi-CTE -- departments where ALL employees earn above company average
WITH company_avg AS (
    SELECT AVG(salary) AS avg_salary
    FROM employees_pm
),
dept_min AS (
    SELECT
        department,
        MIN(salary) AS min_salary
    FROM employees_pm
    GROUP BY department
)
SELECT
    dm.department,
    dm.min_salary,
    ROUND(ca.avg_salary, 2) AS company_avg_salary
FROM dept_min AS dm
CROSS JOIN company_avg AS ca
WHERE dm.min_salary > ca.avg_salary
ORDER BY dm.department;


-- A5: Correlated subquery -- 2nd highest salary per department WITHOUT window functions
SELECT
    e1.department,
    e1.first_name,
    e1.last_name,
    e1.salary
FROM employees_pm AS e1
WHERE (
    SELECT COUNT(DISTINCT e2.salary)
    FROM employees_pm AS e2
    WHERE e2.department = e1.department
      AND e2.salary > e1.salary
) = 1
ORDER BY e1.department, e1.salary DESC;


-- =============================================================
-- PART B: Stretch Problem -- Recursive CTE
-- =============================================================

-- B1: Generate number series 1 to 100 using recursive CTE
WITH RECURSIVE num_series AS (
    SELECT 1 AS n
    UNION ALL
    SELECT n + 1
    FROM num_series
    WHERE n < 100
)
SELECT n FROM num_series;


-- B2: Fill missing dates in sparse time series (orders per day, missing dates = revenue 0)
WITH RECURSIVE date_series AS (
    SELECT MIN(order_date) AS dt
    FROM orders
    UNION ALL
    SELECT dt + INTERVAL '1 day'
    FROM date_series
    WHERE dt < (SELECT MAX(order_date) FROM orders)
),
daily_revenue AS (
    SELECT order_date, SUM(revenue) AS total_revenue
    FROM orders
    GROUP BY order_date
)
SELECT
    ds.dt                                    AS order_date,
    COALESCE(dr.total_revenue, 0)            AS total_revenue
FROM date_series AS ds
LEFT JOIN daily_revenue AS dr
    ON ds.dt = dr.order_date
ORDER BY ds.dt;


-- =============================================================
-- PART C: Interview Ready
-- =============================================================

-- C2: Users who made purchases in 3 or more consecutive months
WITH user_months AS (
    SELECT DISTINCT
        user_id,
        DATE_TRUNC('month', transaction_date)::DATE  AS txn_month
    FROM transactions
),
with_prev AS (
    SELECT
        user_id,
        txn_month,
        LAG(txn_month, 1) OVER (PARTITION BY user_id ORDER BY txn_month) AS prev1,
        LAG(txn_month, 2) OVER (PARTITION BY user_id ORDER BY txn_month) AS prev2
    FROM user_months
),
consecutive AS (
    SELECT DISTINCT user_id
    FROM with_prev
    WHERE prev1 IS NOT NULL
      AND prev2 IS NOT NULL
      AND txn_month = prev1 + INTERVAL '1 month'
      AND prev1 = prev2 + INTERVAL '1 month'
)
SELECT user_id
FROM consecutive
ORDER BY user_id;


-- C3: Rewrite correlated subquery as window function (optimised version)

-- Original (correlated subquery -- O(n^2)):
-- SELECT name, salary
-- FROM employees_pm e1
-- WHERE salary > (SELECT AVG(salary) FROM employees_pm e2
--                 WHERE e2.department = e1.department);

-- Optimised using window function (O(n)):
SELECT
    first_name || ' ' || last_name  AS name,
    salary,
    department,
    ROUND(dept_avg, 2)              AS dept_avg_salary
FROM (
    SELECT
        first_name,
        last_name,
        salary,
        department,
        AVG(salary) OVER (PARTITION BY department) AS dept_avg
    FROM employees_pm
) AS sub
WHERE salary > dept_avg
ORDER BY department, salary DESC;


-- =============================================================
-- PART D: AI-Generated Senior-Level Questions -- Verified Queries
-- =============================================================

-- D1: Find the top 2 revenue-generating products in each category
--     using DENSE_RANK() and a CTE
WITH product_revenue AS (
    SELECT
        c.category_name,
        p.product_name,
        SUM(o.revenue)  AS total_revenue
    FROM orders AS o
    INNER JOIN products AS p ON o.product_id = p.product_id
    INNER JOIN categories AS c ON p.category_id = c.category_id
    GROUP BY c.category_name, p.product_name
),
ranked_products AS (
    SELECT
        category_name,
        product_name,
        total_revenue,
        DENSE_RANK() OVER (
            PARTITION BY category_name
            ORDER BY total_revenue DESC
        ) AS dr
    FROM product_revenue
)
SELECT category_name, product_name, total_revenue, dr AS dense_rank
FROM ranked_products
WHERE dr <= 2
ORDER BY category_name, dr;


-- D2: For each user, calculate the running total of transaction amount
--     and identify the first transaction where running total exceeded 3000
WITH running AS (
    SELECT
        user_id,
        transaction_date,
        amount,
        SUM(amount) OVER (
            PARTITION BY user_id
            ORDER BY transaction_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS running_total
    FROM transactions
),
ranked AS (
    SELECT *,
        ROW_NUMBER() OVER (
            PARTITION BY user_id
            ORDER BY transaction_date
        ) AS rn_all,
        MIN(CASE WHEN running_total >= 3000 THEN transaction_date END)
            OVER (PARTITION BY user_id) AS first_exceed_date
    FROM running
)
SELECT DISTINCT
    user_id,
    first_exceed_date,
    MAX(running_total) OVER (PARTITION BY user_id) AS final_total
FROM ranked
WHERE first_exceed_date IS NOT NULL
ORDER BY user_id;


-- D3: Using a multi-step CTE, find employees who have been with the company
--     longer than the average tenure of their department
WITH tenure_calc AS (
    SELECT
        emp_id,
        first_name || ' ' || last_name    AS employee_name,
        department,
        hire_date,
        EXTRACT(YEAR FROM AGE(CURRENT_DATE, hire_date))  AS years_at_company
    FROM employees_pm
),
dept_avg_tenure AS (
    SELECT
        department,
        AVG(years_at_company)   AS avg_tenure
    FROM tenure_calc
    GROUP BY department
)
SELECT
    tc.employee_name,
    tc.department,
    tc.years_at_company,
    ROUND(dat.avg_tenure, 1)    AS dept_avg_tenure
FROM tenure_calc AS tc
INNER JOIN dept_avg_tenure AS dat
    ON tc.department = dat.department
WHERE tc.years_at_company > dat.avg_tenure
ORDER BY tc.department, tc.years_at_company DESC;
