## 0.828 Expiration dates of independent demands

When independent demands exist for a SKU of SKU:ReplenType of 4, the following logic is used in calculating the expiration dates:

- l When demand is met early, the expiration date is calculated as the sum of original need date and minimum shelf life.
- l When demand is met late, the expiration date is calculated as the sum of search need date and minimum shelf life.
- l When demand is met on time, the expiration date is calculated as the sum of need date and minimum shelf life.
- l Independent demands (customer orders, forecast orders, stock orders) that are unmet have ExpDate as 1/1/1970.
- l The forecast orders that are converted from plan arrivals and vehicle load lines (Fulfillment and Enterprise Supply Planning integration) and are unmet have ExpDate based on the plan arrival or vehicle load line expiration date.

