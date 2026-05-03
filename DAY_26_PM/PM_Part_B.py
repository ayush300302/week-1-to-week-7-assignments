# Mapping to ML Pipeline with Feature References

data_collection = ["last_order_date", "avg_order_value", "credit_limit"]
preprocessing = "Encode city_tier and clean missing financial fields"
training = "Train classification model using churn label"
evaluation = "Measure recall score"
deployment = "Send alerts to retention dashboard"

print(data_collection)
print(preprocessing)
print(training)
print(evaluation)
print(deployment)