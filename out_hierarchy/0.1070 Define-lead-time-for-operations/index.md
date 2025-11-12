## 0.1070 Define lead time for operations

For make orders, Enterprise Supply Planning can calculate lead times that reflect the production rates of each manufacturing step. This is done for any production method that has a step in which a resource is specified (ProductionStep:Res). Enterprise Supply Planning also uses that fixed lead time for manufacturing supply orders with no resource assigned to a step. For sourcing orders, Enterprise Supply Planning uses the estimated fixed lead time in Network:TransLeadTime.

Inhandling and outhandling Resources are always subjected to variable loading (rate based loading) while transportation Resources are always subjected to fixed loading (lead time based loading). Inhandling Resources are loaded backward from the calendarized scheduled arrival date, except when a transport schedule is applicable for the transportation mode (see Use the vessel scheduling feature). While using the vessel scheduling, the inhandling resource is forward loaded from the arrival date of the vessel. If the loading cannot be completed before the need date of the demand, then that specific vessel schedule is considered unsuitable.

Fixed loading is used for loading transportation Resources. Although uniform loading is considered, the load on each bucket is computed in proportion to the time available for loading the bucket. Each bucket is loaded backwards. If capacity is not available in any specific bucket, the deficit capacity is uniformly distributed among the available buckets.

The outhandling resource is loaded backwards so the end of loading on the outhandling resource is exactly offset from the start of loading on the inhandling resource by a duration equal to the Network:TransLeadTime. The transportation lead time is computed exactly from the end of the outhandling until the start of the inhandling.

Enterprise Supply Planning calculates the lead time for the whole supply order as the sum of the load resulting from all routing steps (ProductionStep) plus any buffered lead time specified for the finishedgood SKU (SKUPlanningParam:BufferLeadTime). It bases its calculations on the remaining capacity specified for each resource in CalData:Avail, after subtracting load placed by other orders. It considers the sequencing relationships between steps specified in ProductionStep:NextStepTiming.

In the following example:

- l Steps 1 and 2 are sequential.
- l The need date of the supply order is the end of Day 10.

The buffered lead time of SKU is two days.

|   Production method step |   Resource | Resource availability                          |   Load quantity |
|--------------------------|------------|------------------------------------------------|-----------------|
|                        1 |          1 | Days 4-5: 0 All other days, 7 a.m. - 3 p.m.: 8 |              30 |
|                        2 |          2 | Every day, 7 a.m. - 3 p.m.: 8                  |              30 |

