## 2.246 If the MasterPlanning.AggregateCovDurSupplies property is set to FALSE :

While publishing, all the supplies (minimum and increments) that are created with the same supply method within the coverage duration are not aggregated to a single plan order as the AggregateCovDurSupplies property is set to FALSE . The scheduled date of a single supply is the coverage duration scheduled date, irrespective of the resource loading end date for different supplies within a coverage duration.

Coverage duration is seven days and demands are placed at the Plant with NeedDate as 28th April and 23rd April. When the AggregateCovDurSupplies property is set to FALSE , then the plan orders are created with 500 (1 Minimum and 4 Increments) and 525 (7 increments) quantity each based on the demand quantity of two different demands within one coverage, by populating the same CovDurSchedDate and HeaderSeqNum values for both orders.

