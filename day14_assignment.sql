-- =============================================================
-- Day 14 AM Session -- SQL Assignment
-- PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar
-- =============================================================

-- ---------------------------------------------------------------
-- SETUP: Create tables and insert sample data
-- ---------------------------------------------------------------

CREATE TABLE IF NOT EXISTS departments (
    department_id   SERIAL PRIMARY KEY,
    department_name VARCHAR(100) NOT NULL,
    budget          NUMERIC(12, 2)
);

CREATE TABLE IF NOT EXISTS employees (
    emp_id          SERIAL PRIMARY KEY,
    first_name      VARCHAR(50),
    last_name       VARCHAR(50),
    department_id   INT REFERENCES departments(department_id),
    salary          NUMERIC(10, 2),
    hire_date       DATE,
    manager_id      INT REFERENCES employees(emp_id)
);

INSERT INTO departments (department_name, budget) VALUES
    ('Engineering',  500000.00),
    ('Marketing',    200000.00),
    ('HR',           150000.00),
    ('Finance',      300000.00),
    ('Operations',   250000.00);

INSERT INTO employees (first_name, last_name, department_id, salary, hire_date, manager_id) VALUES
    ('Arjun',   'Sharma',    1, 95000.00, '2019-03-15', NULL),
    ('Priya',   'Patel',     1, 88000.00, '2020-06-01', 1),
    ('Rahul',   'Mehta',     2, 72000.00, '2021-01-10', NULL),
    ('Sneha',   'Desai',     2, 65000.00, '2021-07-20', 3),
    ('Vikram',  'Nair',      3, 55000.00, '2022-02-14', NULL),
    ('Anjali',  'Singh',     4, 80000.00, '2020-11-01', NULL),
    ('Rohan',   'Gupta',     4, 74000.00, '2021-09-15', 6),
    ('Kavita',  'Joshi',     5, 60000.00, '2022-05-10', NULL),
    ('Deepak',  'Kumar',     1, 91000.00, '2018-08-20', 1),
    ('Meera',   'Iyer',      3, 52000.00, '2023-01-05', 5),
    ('Sanjay',  'Rao',       5, 67000.00, '2020-12-01', 8),
    ('Pooja',   'Verma',     2, 69000.00, '2022-08-15', 3),
    ('Kartik',  'Bansal',    1, 84000.00, '2021-04-22', 1),
    ('Nisha',   'Reddy',     4, 77000.00, '2019-09-30', 6),
    ('Amit',    'Tiwari',    5, 63000.00, '2023-03-17', 8);


-- =============================================================
-- PART A: 15 Core Queries
-- =============================================================

-- Query 1: Select all employees
SELECT *
FROM employees;

-- Query 2: Select specific columns with aliases
SELECT
    emp_id          AS "Employee ID",
    first_name      AS "First Name",
    last_name       AS "Last Name",
    salary          AS "Salary (INR)"
FROM employees;

-- Query 3: Filter employees with salary > 70000
SELECT
    first_name,
    last_name,
    salary
FROM employees
WHERE salary > 70000
ORDER BY salary DESC;

-- Query 4: Filter by department and salary
SELECT
    first_name,
    last_name,
    salary
FROM employees
WHERE department_id = 1
  AND salary > 80000;

-- Query 5: ORDER BY with LIMIT (Top 5 earners)
SELECT
    first_name,
    last_name,
    salary
FROM employees
ORDER BY salary DESC
LIMIT 5;

-- Query 6: COUNT employees per department
SELECT
    department_id,
    COUNT(*) AS employee_count
FROM employees
GROUP BY department_id
ORDER BY employee_count DESC;

-- Query 7: AVG salary per department
SELECT
    department_id,
    ROUND(AVG(salary), 2) AS avg_salary
FROM employees
GROUP BY department_id
ORDER BY avg_salary DESC;

-- Query 8: HAVING -- departments with avg salary above 70000
SELECT
    department_id,
    ROUND(AVG(salary), 2) AS avg_salary
FROM employees
GROUP BY department_id
HAVING AVG(salary) > 70000;

-- Query 9: INNER JOIN -- employee with department name
SELECT
    e.first_name,
    e.last_name,
    d.department_name,
    e.salary
FROM employees AS e
INNER JOIN departments AS d
    ON e.department_id = d.department_id
ORDER BY d.department_name;

-- Query 10: LEFT JOIN -- all departments including those with no employees
SELECT
    d.department_name,
    e.first_name,
    e.last_name
FROM departments AS d
LEFT JOIN employees AS e
    ON d.department_id = e.department_id
ORDER BY d.department_name;

-- Query 11: Self JOIN -- employee with their manager name
SELECT
    e.first_name        AS employee_name,
    m.first_name        AS manager_name
FROM employees AS e
LEFT JOIN employees AS m
    ON e.manager_id = m.emp_id;

-- Query 12: Aggregate -- MIN, MAX, SUM per department
SELECT
    d.department_name,
    MIN(e.salary)       AS min_salary,
    MAX(e.salary)       AS max_salary,
    SUM(e.salary)       AS total_salary
FROM employees AS e
INNER JOIN departments AS d
    ON e.department_id = d.department_id
GROUP BY d.department_name
ORDER BY total_salary DESC;

-- Query 13: WHERE with IN and BETWEEN
SELECT
    first_name,
    last_name,
    salary,
    hire_date
FROM employees
WHERE department_id IN (1, 4)
  AND salary BETWEEN 70000 AND 95000
ORDER BY salary DESC;

-- Query 14: String filtering using LIKE
SELECT
    first_name,
    last_name
FROM employees
WHERE first_name LIKE 'A%'
ORDER BY first_name;

-- Query 15: Full summary -- department name, headcount, avg/max salary, department budget
SELECT
    d.department_name,
    COUNT(e.emp_id)             AS headcount,
    ROUND(AVG(e.salary), 2)     AS avg_salary,
    MAX(e.salary)               AS max_salary,
    d.budget                    AS dept_budget
FROM departments AS d
LEFT JOIN employees AS e
    ON d.department_id = e.department_id
GROUP BY d.department_name, d.budget
ORDER BY d.budget DESC;


-- =============================================================
-- PART A: EXPLAIN for 3 queries
-- =============================================================

-- EXPLAIN 1: Simple filter
EXPLAIN
SELECT first_name, last_name, salary
FROM employees
WHERE salary > 70000;

-- EXPLAIN 2: JOIN query
EXPLAIN
SELECT e.first_name, d.department_name
FROM employees AS e
INNER JOIN departments AS d
    ON e.department_id = d.department_id;

-- EXPLAIN 3: Aggregation with GROUP BY
EXPLAIN
SELECT department_id, ROUND(AVG(salary), 2) AS avg_salary
FROM employees
GROUP BY department_id;


-- =============================================================
-- PART B: Stretch Problem
-- =============================================================

CREATE TABLE IF NOT EXISTS projects (
    project_id      SERIAL PRIMARY KEY,
    project_name    VARCHAR(100) NOT NULL,
    lead_emp_id     INT REFERENCES employees(emp_id),
    budget          NUMERIC(12, 2),
    start_date      DATE,
    end_date        DATE
);

INSERT INTO projects (project_name, lead_emp_id, budget, start_date, end_date) VALUES
    ('AI Chatbot Platform',     1, 180000.00, '2024-01-01', '2024-06-30'),
    ('Marketing Campaign Q1',   3, 85000.00,  '2024-02-01', '2024-04-30'),
    ('HR Automation Tool',      5, 60000.00,  '2024-03-01', '2024-08-31'),
    ('Financial Dashboard',     6, 120000.00, '2024-01-15', '2024-07-15'),
    ('Ops Optimization',        8, 95000.00,  '2024-04-01', '2024-09-30');

-- B1: 3-table JOIN -- employee name, department budget, project budget
SELECT
    e.first_name || ' ' || e.last_name  AS employee_name,
    d.department_name,
    d.budget                            AS department_budget,
    p.project_name,
    p.budget                            AS project_budget
FROM projects AS p
INNER JOIN employees AS e
    ON p.lead_emp_id = e.emp_id
INNER JOIN departments AS d
    ON e.department_id = d.department_id
ORDER BY d.department_name;

-- B2: Departments where total project budget exceeds department budget
SELECT
    d.department_name,
    d.budget                            AS department_budget,
    SUM(p.budget)                       AS total_project_budget
FROM departments AS d
INNER JOIN employees AS e
    ON d.department_id = e.department_id
INNER JOIN projects AS p
    ON p.lead_emp_id = e.emp_id
GROUP BY d.department_name, d.budget
HAVING SUM(p.budget) > d.budget
ORDER BY total_project_budget DESC;


-- =============================================================
-- PART C: Interview Ready
-- =============================================================

-- C2: Each employee's name, salary, and department avg salary
--     for employees earning above company-wide average
SELECT
    e.first_name || ' ' || e.last_name  AS employee_name,
    e.salary,
    dept_avg.avg_salary                 AS dept_avg_salary
FROM employees AS e
INNER JOIN (
    SELECT department_id, ROUND(AVG(salary), 2) AS avg_salary
    FROM employees
    GROUP BY department_id
) AS dept_avg
    ON e.department_id = dept_avg.department_id
WHERE e.salary > (SELECT AVG(salary) FROM employees)
ORDER BY e.salary DESC;

-- C3: Corrected version of the buggy query
-- BUG: WHERE clause cannot use aggregate functions; must use HAVING
SELECT
    department_id,
    ROUND(AVG(salary), 2) AS avg_sal
FROM employees
GROUP BY department_id
HAVING AVG(salary) > 70000;


-- =============================================================
-- PART D: AI-Generated Interview Questions -- Verified Queries
-- =============================================================

-- D1: Find all departments that have more than 2 employees
--     using a JOIN and aggregation
SELECT
    d.department_name,
    COUNT(e.emp_id) AS employee_count
FROM departments AS d
INNER JOIN employees AS e
    ON d.department_id = e.department_id
GROUP BY d.department_name
HAVING COUNT(e.emp_id) > 2
ORDER BY employee_count DESC;

-- D2: NULL handling -- show all employees and their manager name;
--     display 'No Manager' if manager_id is NULL
SELECT
    e.first_name || ' ' || e.last_name          AS employee_name,
    COALESCE(m.first_name || ' ' || m.last_name, 'No Manager') AS manager_name
FROM employees AS e
LEFT JOIN employees AS m
    ON e.manager_id = m.emp_id;

-- D3: Performance -- find employees earning more than the
--     average salary of their own department
SELECT
    e.first_name,
    e.last_name,
    e.salary,
    dept_avg.avg_salary
FROM employees AS e
INNER JOIN (
    SELECT department_id, AVG(salary) AS avg_salary
    FROM employees
    GROUP BY department_id
) AS dept_avg
    ON e.department_id = dept_avg.department_id
WHERE e.salary > dept_avg.avg_salary
ORDER BY e.salary DESC;

-- D4: List employees who joined in the same year as at least
--     one other employee in a different department
SELECT DISTINCT
    e.first_name,
    e.last_name,
    EXTRACT(YEAR FROM e.hire_date) AS hire_year
FROM employees AS e
WHERE EXTRACT(YEAR FROM e.hire_date) IN (
    SELECT EXTRACT(YEAR FROM e2.hire_date)
    FROM employees AS e2
    WHERE e2.department_id <> e.department_id
)
ORDER BY hire_year;

-- D5: Rank employees by salary within each department
--     (uses window function -- preview of PM session)
SELECT
    e.first_name || ' ' || e.last_name  AS employee_name,
    d.department_name,
    e.salary,
    RANK() OVER (
        PARTITION BY e.department_id
        ORDER BY e.salary DESC
    ) AS salary_rank
FROM employees AS e
INNER JOIN departments AS d
    ON e.department_id = d.department_id
ORDER BY d.department_name, salary_rank;
