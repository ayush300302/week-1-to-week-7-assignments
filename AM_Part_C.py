# Evaluation Strategy

priority_metric = "Recall"

business_reason = (
"Company should prioritize recall because missing a high-value pharmacy churn case "
"is more costly than contacting extra pharmacies unnecessarily."
)

trade_off = (
"Higher recall may reduce precision, meaning more pharmacies may be contacted even if "
"they were not going to churn."
)

print(priority_metric)
print(business_reason)
print(trade_off)