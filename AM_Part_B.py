# 5-Stage ML Pipeline Mapping for Pharmalink Dataset

pipeline_steps = {
"Data Collection": "Collect behavioral features like last_order_date, order_frequency_60d and app_sessions_30d",
"Data Preprocessing": "Handle missing values and encode city_tier categorical variable",
"Model Training": "Train classification model using features like credit_utilization_ratio and avg_order_value",
"Model Evaluation": "Evaluate model using recall score on will_churn_next_30d",
"Deployment": "Deploy churn prediction model into CRM system to alert retention team"
}

for step, action in pipeline_steps.items():
    print(step, ":", action)