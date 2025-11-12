## 0.800 Notes :

- l PlanOrder : The scheduled date of an aggregated plan order is the immediate (next) coverage duration start date. The start date of a plan order is the earliest of all start dates of all plan orders that are aggregated.
- l PlanArrival : The scheduled arrival date of an aggregated plan arrival is the immediate (next) coverage duration start date. The scheduled shipment date is the latest of all scheduled shipment dates of all plan arrivals that are aggregated. It cannot reflect the actual resource loads of out handling and in handling resources correctly, if sourcing requirements are specified.
- l PlanPurch : The scheduled date of an aggregated plan purchase is the immediate (next) coverage duration start date. The start date of a plan purchase is the latest of all start dates of all plan orders that are aggregated.

If multiple supplies with more than one supply method for the same SKU exist in a particular coverage duration, multiple aggregated supplies exist in the same coverage duration for a supply method. Each supply scheduled date is the coverage duration start date.

Scenarios to explain the coverage duration logic

