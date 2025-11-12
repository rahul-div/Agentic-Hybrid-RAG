## 0.1213 Notes :

- l Remove excess and postponement of supplies are not respected when using the excess consumption feature.
- l Only one non-storable SKU is considered in a supply chain of a finished good (depth and width of BOM). If more than one SKU is defined as non-storable, all SKUs are considered storable and an appropriate exception is thrown.
- l The freeze durations defined for SKUs and the No New Start Date values mentioned on the supply methods are not respected when consuming the excess bulk and creating excess PlanOrder for parent SKUs.
- l Schedule supplies for SKUs which are defined as non-storable, should either be a scheduled receipt or firm plan order. However, it will not be consumed by parent Scheduled Receipts, Firm plan orders or new Excess production orders.
- l SKU-OH, Inventory, PurchOrder, FirmPlanPurch, VehicleLoadLine, FirmPlanArriv, PurchMethod, and Sourcing if defined for a non-storable subord are ignored (not considered in planning) and corresponding exceptions are thrown.
- l SchedRcpts on parents of non-storable bulk subord with SchedRcpts:ExplodeSw = '1' triggers production for non-storable bulk. However, the remaining excess bulk will not be consumed by parent Scheduled Receipts, Firm plan orders or new Excess production orders.
- l Finish calendar defined on the production method will not be respected for the excess production orders.
- l MaxStartDur and MaxFinDur defined on the production method will not be respected for the

excess production orders.

- l Co-Product modelling, Supersession, and OPC are not supported currently.

