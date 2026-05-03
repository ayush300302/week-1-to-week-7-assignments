import pandas as pd
import numpy as np
from datetime import date, timedelta

categories_data = {
    'category_id':   [1, 2, 3, 4],
    'category_name': ['Electronics', 'Clothing', 'Books', 'Home & Kitchen']
}

products_data = {
    'product_id':   [1, 2, 3, 4, 5, 6, 7, 8],
    'product_name': ['Laptop', 'Smartphone', 'T-Shirt', 'Jeans', 'Python Book', 'SQL Book', 'Mixer Grinder', 'Air Fryer'],
    'category_id':  [1, 1, 2, 2, 3, 3, 4, 4]
}

orders_data = {
    'order_id':    list(range(1, 21)),
    'product_id':  [1,2,3,4,1,5,6,2,7,8,1,3,4,2,5,6,7,8,1,2],
    'customer_id': [101,102,103,104,105,101,106,107,108,102,109,110,103,111,104,105,106,107,108,109],
    'city':        ['Mumbai','Mumbai','Delhi','Delhi','Bangalore','Mumbai','Bangalore','Chennai','Chennai','Mumbai',
                    'Delhi','Bangalore','Delhi','Chennai','Mumbai','Bangalore','Chennai','Mumbai','Delhi','Bangalore'],
    'order_date':  pd.to_datetime(['2024-01-05','2024-01-12','2024-01-18','2024-01-25','2024-02-03',
                                    '2024-02-08','2024-02-14','2024-02-20','2024-02-27','2024-03-04',
                                    '2024-03-10','2024-03-15','2024-03-22','2024-03-28','2024-04-05',
                                    '2024-04-11','2024-04-18','2024-04-24','2024-05-02','2024-05-09']),
    'revenue':     [75000,30000,1500,2800,80000,500,450,28000,4500,6500,
                    72000,1800,3200,31000,600,480,4800,7200,78000,29000]
}

transactions_data = {
    'transaction_id': list(range(1, 16)),
    'user_id':        [1,1,1,1,2,2,3,3,3,4,4,4,4,5,5],
    'transaction_date': pd.to_datetime(['2024-01-10','2024-02-14','2024-03-05','2024-04-20',
                                         '2024-01-05','2024-03-18','2024-02-10','2024-03-22',
                                         '2024-04-11','2024-01-25','2024-02-28','2024-03-30',
                                         '2024-04-15','2024-02-07','2024-04-19']),
    'amount': [1500,2300,1800,900,500,700,1200,1500,800,2000,1800,2200,1600,300,500]
}

employees_data = {
    'emp_id':      list(range(1, 16)),
    'first_name':  ['Arjun','Priya','Deepak','Kartik','Rahul','Sneha','Pooja','Vikram','Meera','Anjali','Rohan','Nisha','Kavita','Sanjay','Amit'],
    'last_name':   ['Sharma','Patel','Kumar','Bansal','Mehta','Desai','Verma','Nair','Iyer','Singh','Gupta','Reddy','Joshi','Rao','Tiwari'],
    'department':  ['Engineering','Engineering','Engineering','Engineering','Marketing','Marketing','Marketing','HR','HR','Finance','Finance','Finance','Operations','Operations','Operations'],
    'salary':      [95000,88000,91000,84000,72000,65000,69000,55000,52000,80000,74000,77000,60000,67000,63000],
    'hire_date':   pd.to_datetime(['2019-03-15','2020-06-01','2018-08-20','2021-04-22','2021-01-10','2021-07-20','2022-08-15','2022-02-14','2023-01-05','2020-11-01','2021-09-15','2019-09-30','2022-05-10','2020-12-01','2023-03-17'])
}

cat = pd.DataFrame(categories_data)
prod = pd.DataFrame(products_data)
orders = pd.DataFrame(orders_data)
txn = pd.DataFrame(transactions_data)
emp = pd.DataFrame(employees_data)

orders_full = orders.merge(prod, on='product_id').merge(cat, on='category_id')

print("=" * 60)
print("PART A -- Window Functions & CTEs")
print("=" * 60)

print("\n--- A1: Cumulative Revenue per Category ---")
orders_full_sorted = orders_full.sort_values(['category_name', 'order_date'])
orders_full_sorted['cumulative_revenue'] = orders_full_sorted.groupby('category_name')['revenue'].cumsum()
print(orders_full_sorted[['category_name','order_date','revenue','cumulative_revenue']].to_string(index=False))

print("\n--- A2: Top-3 Customers by Revenue per City ---")
city_cust = orders.groupby(['city','customer_id'])['revenue'].sum().reset_index(name='total_revenue')
city_cust['rank'] = city_cust.groupby('city')['total_revenue'].rank(method='first', ascending=False).astype(int)
top3 = city_cust[city_cust['rank'] <= 3].sort_values(['city','rank'])
print(top3.to_string(index=False))

print("\n--- A3: Month-over-Month Revenue Change % ---")
orders['month'] = orders['order_date'].dt.to_period('M').astype(str)
monthly = orders.groupby('month')['revenue'].sum().reset_index(name='total_revenue')
monthly['prev_revenue'] = monthly['total_revenue'].shift(1)
monthly['mom_change_pct'] = ((monthly['total_revenue'] - monthly['prev_revenue']) / monthly['prev_revenue'] * 100).round(2)
monthly['status'] = monthly['mom_change_pct'].apply(lambda x: 'FLAG: Drop > 5%' if pd.notna(x) and x < -5 else 'OK')
print(monthly.to_string(index=False))

print("\n--- A4: Departments where ALL employees earn above company average ---")
company_avg = emp['salary'].mean()
dept_min = emp.groupby('department')['salary'].min().reset_index(name='min_salary')
result = dept_min[dept_min['min_salary'] > company_avg].copy()
result['company_avg_salary'] = round(company_avg, 2)
print(result.to_string(index=False))
print(f"Company average salary: {round(company_avg, 2)}")

print("\n--- A5: 2nd Highest Salary per Department ---")
rows = []
for dept, group in emp.groupby('department'):
    unique_salaries = sorted(group['salary'].unique(), reverse=True)
    if len(unique_salaries) >= 2:
        second = unique_salaries[1]
        matched = group[group['salary'] == second][['first_name','last_name','salary']].copy()
        matched.insert(0, 'department', dept)
        rows.append(matched)
result_a5 = pd.concat(rows) if rows else pd.DataFrame()
print(result_a5.sort_values('department').to_string(index=False))

print("\n" + "=" * 60)
print("PART B -- Recursive CTE Equivalents")
print("=" * 60)

print("\n--- B1: Number Series 1 to 100 ---")
num_series = pd.DataFrame({'n': range(1, 101)})
print(num_series.T)

print("\n--- B2: Fill Missing Dates in Sparse Time Series ---")
daily = orders.groupby('order_date')['revenue'].sum().reset_index(name='total_revenue')
date_range = pd.date_range(start=orders['order_date'].min(), end=orders['order_date'].max(), freq='D')
all_dates = pd.DataFrame({'order_date': date_range})
filled = all_dates.merge(daily, on='order_date', how='left').fillna(0)
filled['total_revenue'] = filled['total_revenue'].astype(int)
print(filled.to_string(index=False))

print("\n" + "=" * 60)
print("PART C -- Interview Coding Solutions")
print("=" * 60)

print("\n--- C2: Users with purchases in 3+ consecutive months ---")
txn['txn_month'] = txn['transaction_date'].dt.to_period('M')
user_months = txn.drop_duplicates(['user_id','txn_month'])[['user_id','txn_month']].sort_values(['user_id','txn_month'])
user_months['prev1'] = user_months.groupby('user_id')['txn_month'].shift(1)
user_months['prev2'] = user_months.groupby('user_id')['txn_month'].shift(2)
user_months['consecutive'] = (
    user_months['prev1'].notna() &
    user_months['prev2'].notna() &
    (user_months['txn_month'] == user_months['prev1'] + 1) &
    (user_months['prev1'] == user_months['prev2'] + 1)
)
consec_users = user_months[user_months['consecutive']]['user_id'].unique()
print(f"Users with 3+ consecutive months of purchases: {sorted(consec_users)}")

print("\n--- C3: Optimised -- employees earning above dept avg (window function) ---")
emp['dept_avg'] = emp.groupby('department')['salary'].transform('mean').round(2)
result_c3 = emp[emp['salary'] > emp['dept_avg']][['first_name','last_name','salary','department','dept_avg']]
result_c3['name'] = result_c3['first_name'] + ' ' + result_c3['last_name']
print(result_c3[['name','salary','department','dept_avg']].sort_values(['department','salary'], ascending=[True,False]).to_string(index=False))

print("\n" + "=" * 60)
print("PART D -- AI-Generated Senior-Level Questions Verified")
print("=" * 60)

print("\n--- D1: Top-2 Revenue Products per Category (DENSE_RANK equivalent) ---")
prod_rev = orders_full.groupby(['category_name','product_name'])['revenue'].sum().reset_index(name='total_revenue')
prod_rev['dense_rank'] = prod_rev.groupby('category_name')['total_revenue'].rank(method='dense', ascending=False).astype(int)
d1 = prod_rev[prod_rev['dense_rank'] <= 2].sort_values(['category_name','dense_rank'])
print(d1.to_string(index=False))

print("\n--- D2: Running total per user; first date running total exceeded 3000 ---")
txn_sorted = txn.sort_values(['user_id','transaction_date'])
txn_sorted['running_total'] = txn_sorted.groupby('user_id')['amount'].cumsum()
exceeded = txn_sorted[txn_sorted['running_total'] >= 3000].groupby('user_id').first().reset_index()
exceeded = exceeded[['user_id','transaction_date','running_total']].rename(columns={'transaction_date':'first_exceed_date'})
print(exceeded.to_string(index=False))

print("\n--- D3: Employees with longer tenure than dept average ---")
today = pd.Timestamp.today()
emp['years_at_company'] = ((today - emp['hire_date']).dt.days / 365.25).astype(int)
dept_avg_tenure = emp.groupby('department')['years_at_company'].mean().reset_index(name='avg_tenure')
d3 = emp.merge(dept_avg_tenure, on='department')
d3 = d3[d3['years_at_company'] > d3['avg_tenure']].copy()
d3['employee_name'] = d3['first_name'] + ' ' + d3['last_name']
d3['dept_avg_tenure'] = d3['avg_tenure'].round(1)
print(d3[['employee_name','department','years_at_company','dept_avg_tenure']].sort_values(['department','years_at_company'], ascending=[True,False]).to_string(index=False))
