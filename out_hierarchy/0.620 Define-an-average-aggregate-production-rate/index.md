## 0.620 Define an average aggregate production rate

If multiple production methods share a resource to produce multiple items and there is a capacity constraint on the resource, the demand for the item that can be produced more is met first and the remaining resource capacity is utilized to meet the demand for the other items. In this case, the average aggregate production rate in each time bucket is equal to 1/ (Total hours of utilization of the resource / total produced quantity of all items).

You can specify an average aggregate production rate for each time bucket and enable the solver to use this value when the Generate Master Plan (LpOpt) process is run. This balances the resource load between a production method with a high production rate and a production method with a low production rate. Both production methods use their individual production rate and the average production rate is the total supply quantity divided by the total load quantity.

1. In the Cal table, define a production capacity calendar (Cal:Type is 10).
2. In the CalPattern table, define a pattern for this calendar.
3. For this calendar, enter the following attributes in the CalAttribute:Attribute column:
4. l 6 - Avail : In the corresponding CalAttribute:Value column, enter the production capacity of the resource during regular time.
5. l 48 - Minimum Aggregate ProdRate : In the corresponding CalAttribute:Value column, enter the average aggregate production rate that must be considered when planning.
6. l 49 - Maximum Aggregate ProdRate : In the corresponding CalAttribute:Value column, enter the average aggregate production rate that must be considered when planning.
4. In the Res:Cal column enter the calendar name, to associate the calendar with the resource.

Deep Tree, MAP, SPARQ

Do not support the feature.

LPOpt

Supports the feature.

When creating an objective set in the Define Optimization Goals process page, enter the Meet target average load on resource objective as part of the objective set. The solver considers the time-phased average aggregate production rate when the Generate Master Plan (LpOpt) process is run.

