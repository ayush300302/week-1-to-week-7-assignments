import pandas as pd
import numpy as np

departments_data = {
    'department_id':   [1, 2, 3, 4, 5],
    'department_name': ['Engineering', 'Marketing', 'HR', 'Finance', 'Operations'],
    'budget':          [500000.00, 200000.00, 150000.00, 300000.00, 250000.00]
}

employees_data = {
    'emp_id':        [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15],
    'first_name':    ['Arjun','Priya','Rahul','Sneha','Vikram','Anjali','Rohan','Kavita','Deepak','Meera','Sanjay','Pooja','Kartik','Nisha','Amit'],
    'last_name':     ['Sharma','Patel','Mehta','Desai','Nair','Singh','Gupta','Joshi','Kumar','Iyer','Rao','Verma','Bansal','Reddy','Tiwari'],
    'department_id': [1,1,2,2,3,4,4,5,1,3,5,2,1,4,5],
    'salary':        [95000,88000,72000,65000,55000,80000,74000,60000,91000,52000,67000,69000,84000,77000,63000],
    'hire_date':     pd.to_datetime(['2019-03-15','2020-06-01','2021-01-10','2021-07-20','2022-02-14','2020-11-01','2021-09-15','2022-05-10','2018-08-20','2023-01-05','2020-12-01','2022-08-15','2021-04-22','2019-09-30','2023-03-17']),
    'manager_id':    [None,1,None,3,None,None,6,None,1,5,8,3,1,6,8]
}

projects_data = {
    'project_id':   [1,2,3,4,5],
    'project_name': ['AI Chatbot Platform','Marketing Campaign Q1','HR Automation Tool','Financial Dashboard','Ops Optimization'],
    'lead_emp_id':  [1,3,5,6,8],
    'budget':       [180000,85000,60000,120000,95000],
    'start_date':   pd.to_datetime(['2024-01-01','2024-02-01','2024-03-01','2024-01-15','2024-04-01']),
    'end_date':     pd.to_datetime(['2024-06-30','2024-04-30','2024-08-31','2024-07-15','2024-09-30'])
}

emp = pd.DataFrame(employees_data)
dept = pd.DataFrame(departments_data)
proj = pd.DataFrame(projects_data)

print("=" * 60)
print("PART A - Pandas Equivalents of 15 SQL Queries")
print("=" * 60)

print("\n--- Query 1: All employees ---")
print(emp)

print("\n--- Query 2: Selected columns with rename ---")
q2 = emp[['emp_id','first_name','last_name','salary']].rename(columns={
    'emp_id':'Employee ID','first_name':'First Name',
    'last_name':'Last Name','salary':'Salary (INR)'
})
print(q2)

print("\n--- Query 3: Salary > 70000, sorted descending ---")
q3 = emp[emp['salary'] > 70000][['first_name','last_name','salary']].sort_values('salary', ascending=False)
print(q3)

print("\n--- Query 4: Engineering dept + salary > 80000 ---")
q4 = emp[(emp['department_id'] == 1) & (emp['salary'] > 80000)][['first_name','last_name','salary']]
print(q4)

print("\n--- Query 5: Top 5 earners ---")
q5 = emp[['first_name','last_name','salary']].sort_values('salary', ascending=False).head(5)
print(q5)

print("\n--- Query 6: Employee count per department ---")
q6 = emp.groupby('department_id').size().reset_index(name='employee_count').sort_values('employee_count', ascending=False)
print(q6)

print("\n--- Query 7: Average salary per department ---")
q7 = emp.groupby('department_id')['salary'].mean().round(2).reset_index(name='avg_salary').sort_values('avg_salary', ascending=False)
print(q7)

print("\n--- Query 8: Departments with avg salary > 70000 ---")
q8 = emp.groupby('department_id')['salary'].mean().round(2).reset_index(name='avg_salary')
q8 = q8[q8['avg_salary'] > 70000]
print(q8)

print("\n--- Query 9: INNER JOIN - employee with department name ---")
q9 = emp.merge(dept, on='department_id', how='inner')[['first_name','last_name','department_name','salary']].sort_values('department_name')
print(q9)

print("\n--- Query 10: LEFT JOIN - all departments including those without employees ---")
q10 = dept.merge(emp, on='department_id', how='left')[['department_name','first_name','last_name']].sort_values('department_name')
print(q10)

print("\n--- Query 11: Self JOIN - employee with manager name ---")
emp_mgr = emp[['emp_id','first_name']].rename(columns={'emp_id':'manager_id','first_name':'manager_name'})
q11 = emp.merge(emp_mgr, on='manager_id', how='left')[['first_name','manager_name']]
q11.columns = ['employee_name','manager_name']
print(q11)

print("\n--- Query 12: MIN, MAX, SUM salary per department ---")
q12 = emp.merge(dept, on='department_id')[['department_name','salary']].groupby('department_name').agg(
    min_salary=('salary','min'),
    max_salary=('salary','max'),
    total_salary=('salary','sum')
).reset_index().sort_values('total_salary', ascending=False)
print(q12)

print("\n--- Query 13: WHERE IN + BETWEEN ---")
q13 = emp[(emp['department_id'].isin([1,4])) & (emp['salary'].between(70000, 95000))][['first_name','last_name','salary','hire_date']].sort_values('salary', ascending=False)
print(q13)

print("\n--- Query 14: LIKE 'A%' - names starting with A ---")
q14 = emp[emp['first_name'].str.startswith('A')][['first_name','last_name']].sort_values('first_name')
print(q14)

print("\n--- Query 15: Full summary per department ---")
q15 = emp.merge(dept, on='department_id', how='right').groupby(['department_name','budget']).agg(
    headcount=('emp_id','count'),
    avg_salary=('salary', lambda x: round(x.mean(), 2) if x.notna().any() else 0),
    max_salary=('salary','max')
).reset_index().rename(columns={'budget':'dept_budget'}).sort_values('dept_budget', ascending=False)
print(q15)

print("\n" + "=" * 60)
print("PART B - Projects 3-table JOIN")
print("=" * 60)

print("\n--- B1: 3-table JOIN ---")
b1 = proj.merge(emp, left_on='lead_emp_id', right_on='emp_id').merge(dept, on='department_id')
b1['employee_name'] = b1['first_name'] + ' ' + b1['last_name']
b1 = b1[['employee_name','department_name','budget_y','project_name','budget_x']].rename(columns={
    'budget_y':'department_budget','budget_x':'project_budget'
}).sort_values('department_name')
print(b1)

print("\n--- B2: Departments where total project budget > department budget ---")
b2_merged = proj.merge(emp, left_on='lead_emp_id', right_on='emp_id').merge(dept, on='department_id')
b2 = b2_merged.groupby(['department_name','budget_y'])['budget_x'].sum().reset_index()
b2.columns = ['department_name','department_budget','total_project_budget']
b2 = b2[b2['total_project_budget'] > b2['department_budget']].sort_values('total_project_budget', ascending=False)
print(b2)

print("\n" + "=" * 60)
print("PART C - Employees above company average, with dept avg")
print("=" * 60)

company_avg = emp['salary'].mean()
dept_avg = emp.groupby('department_id')['salary'].mean().round(2).reset_index(name='dept_avg_salary')
c2 = emp.merge(dept_avg, on='department_id')
c2 = c2[c2['salary'] > company_avg].copy()
c2['employee_name'] = c2['first_name'] + ' ' + c2['last_name']
print(c2[['employee_name','salary','dept_avg_salary']].sort_values('salary', ascending=False))

print(f"\nCompany-wide average salary: {round(company_avg, 2)}")

print("\n" + "=" * 60)
print("PART D - AI-Generated Query Verification")
print("=" * 60)

print("\n--- D1: Departments with more than 2 employees ---")
d1 = emp.merge(dept, on='department_id').groupby('department_name').size().reset_index(name='employee_count')
d1 = d1[d1['employee_count'] > 2].sort_values('employee_count', ascending=False)
print(d1)

print("\n--- D2: NULL handling - show manager or 'No Manager' ---")
emp_copy = emp.copy()
emp_copy['manager_name'] = emp_copy['manager_id'].apply(
    lambda mid: emp[emp['emp_id'] == mid]['first_name'].values[0] + ' ' + emp[emp['emp_id'] == mid]['last_name'].values[0]
    if pd.notna(mid) else 'No Manager'
)
emp_copy['employee_name'] = emp_copy['first_name'] + ' ' + emp_copy['last_name']
print(emp_copy[['employee_name','manager_name']])

print("\n--- D3: Employees earning above their dept average ---")
d3 = emp.merge(dept_avg, on='department_id')
d3 = d3[d3['salary'] > d3['dept_avg_salary']][['first_name','last_name','salary','dept_avg_salary']].sort_values('salary', ascending=False)
print(d3)

print("\n--- D5: Rank employees by salary within each department ---")
emp_dept = emp.merge(dept, on='department_id').copy()
emp_dept['salary_rank'] = emp_dept.groupby('department_id')['salary'].rank(method='min', ascending=False).astype(int)
emp_dept['employee_name'] = emp_dept['first_name'] + ' ' + emp_dept['last_name']
print(emp_dept[['employee_name','department_name','salary','salary_rank']].sort_values(['department_name','salary_rank']))
