## 0.1539 Prerequisite

The following is the prerequisite to enable 'Plan Analysis TVQ to populate ExpOH' for the DSI inheritance and propagation feature:

- l In System Properties &gt; SCPO Suite (Application) &gt; TVQ (Properties for), select the RealizeWIPsOnRevisedDate property.
- l In System Properties &gt; SCPO Suite (Application) &gt; TVQ (Properties for), select the RealizeWIPsOnRevisedExpDate property.

The matrix considering the RevisedExpDate instead of the ExpDate for scheduled supply is as follows:

| Sched Supply Type   |   ActionAllowedSw | InheritExpDateSw   | Column from which the date of ExpOH is considered in Plan Analysis   |
|---------------------|-------------------|--------------------|----------------------------------------------------------------------|
| VLL/FPA             |                 0 | NA                 | RevisedExpDate                                                       |
| VLL/FPA             |                 1 | NA                 | RevisedExpDate                                                       |
| SR/FPO              |                 0 | 1                  | RevisedExpDate                                                       |
| SR/FPO              |                 1 | 1                  | RevisedExpDate                                                       |
| SR/FPO              |                 0 | 0                  | ExpDate*                                                             |
| SR/FPO              |                 1 | 0                  | RevisedExpDate                                                       |
| PurchOrder/FPA      |                 0 | NA                 | ExpDate                                                              |
| PurchOrder/FPA      |                 1 | NA                 | ExpDate                                                              |

Note : * indicates that RevisedExpDate populated by Deep Tree will be the same as ExpDate and the date of ExpOH = RevisedExpDate = ExpDate.

Deep Tree updates RevisedExpDate from ExpDate in VehicleLoadLine and displays ExpOH based on the RevisedExpDate value on the Plan Analysis page when SourceStatus is 3 and DestStatus is 1.

