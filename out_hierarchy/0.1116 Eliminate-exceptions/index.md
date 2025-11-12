## 0.1116 Eliminate exceptions

Ensure that all input data, such as the following values, are accurate and use the appropriate unit of measure. If all data is accurate, try increasing one or more of the following values to eliminate exceptions:

- l The total lead time (ProductionMethod:LeadTime, SKUPlanningParam:BufferLeadTime, Network:TransLeadTime, Network:LoadTime, Network:UnloadTime).
- l The rate of one or more of the Resources used by the production method (ProductionStep:ProdRate, SourcingRequirement:Rate).
- l The maximum capacity of the manufacturing, outhandling, transportation, and inhandling resource (CalData:Avail), within the lead time for the supply order.

