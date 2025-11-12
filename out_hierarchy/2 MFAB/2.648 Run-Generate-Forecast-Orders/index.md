## 2.648 Run Generate Forecast Orders

Run the Generate Forecast Orders process to convert the dependent demands (DepDmdStatic) at aggregate SKU level to forecast orders based on the aggregate duration. Single aggregated forecast order is created for the dependent demands at the aggregate SKU level within the aggregation duration (SKUPlanningParam:MPSCovDur). The FcstOrder table columns are updated as follows:

- l Priority : The priority of the forecast order in the aggregation duration is set to the highest priority of all the finished good SKUs that are parents to the aggregate SKU.

Note : Only the parent SKUs that have independent demands in the aggregation duration can be considered while determining the forecast order priority

- l Qty : Sum of DepDmdStatic:Qty of all aggregate SKUs in the aggregation duration

- l MaxLateDur : MaxLateDur is set to the minimum MaxLateDur of all finished good SKUs that are parents to the aggregate SKU in the aggregation duration

Note : Only the parent SKUs that have independent demands in the aggregation duration can be considered while determining the forecast order MaxLateDur

- l NeedDate : NeedDate is set to the date belonging to the first minute of the aggregation duration start date
- l DmdType : The DmdType is set to aggregate SKU demand (Type:3)
- l MaxEarlyDur : MaxEarlyDur is set to the minimum MaxEarlyDur of the finished good SKUs that are parents to the aggregate SKU in the aggregation duration

Note : Only the parent SKUs that have independent demands in the aggregation duration can be considered while determining the forecast order MaxEarlyDur

