## 0.1324 Priority of WIPs for revision

The Priority column in the SchedRcpts , VehicleLoadLine , PurchOrder , PlanOrder , PlanArriv , and PlanPurch tables is used to define the priority of WIPs. During WIP revision, the deterministic criterion to sort the WIPs (scheduled and firm supplies) uses the following parameters sequentially:

- l WIP priority : Low number means high priority. If a WIP's priority is zero, the WIP is processed after all WIPs with priority greater than zero are processed.
- l SKU level : High level SKU's WIPs are processed first (Plan level in descending order).
- l Scheduled or firm supply's end date : WIP with earliest end date is processed first.
- l Scheduled or firm supply's start date : WIP with earliest start date is processed first.
- l Quantity : WIP with less quantity is processed first.
- l Item : Item names are sorted in alphabetical order and processed.
- l Location : Location names are sorted in alphabetical order and processed.
- l Release name of the WIP operation plan : The operation plan names are sorted in alphabetical order and processed. The release names contain the sequence number. Therefore, the release names are sorted in ascending order of the sequence number.

Example : There are two scheduled receipts for 200 units (quantity) of Item1 each and the scheduled dates are 1st January 2016 (priority: 1) and 2nd January 2016 (priority: 2). Both WIPs are actionable. Item1 is manufactured from raw\_m. Capacity of 100 units every day is available from 10th January 2016 to the plan end date. 200 units of the constrained dependent material raw\_m is available on 15th January 2016. When the Generate Master Plan (MAP) process is run with the WIP revision workflow enabled, the scheduled date of the high priority scheduled receipt is revised to 17th January 2016. The low priority scheduled receipt is cancelled because of insufficient raw material and the corresponding revised date is displayed as the Plan End date.

MAP

Supports the feature.

Deep Tree, LPOpt, SPARQ

Do not support the feature.

