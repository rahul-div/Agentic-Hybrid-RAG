## 2.2013 Pre-requisites

All the required TVQs responsible for the report must be selected in the Plan Analysis instance page and the Store SKU Projection process must be run with the option set having the selected Plan Analysis instance. This populates the SKUProjStatic table from where the values are considered in the report.

TVQs include the following:

- l TotDmd
- l FONeedunit
- l CONeedunit
- l TotSupply
- l DepDmd
- l Schedrcpts
- l PurchOrder
- l PlanPurch
- l PlanOrder
- l PlanArriv
- l PlanShip
- l FirmPlanOrder
- l FirmPlanArriv
- l FirmPlanShip
- l ProjAvail
- l ProjOH
- l CovDur
- l TotIntranstIn
- l TotIntransitOut
- l NetCommittedFcst
- l NetSurplusFcst

The properties from Plan Analysis (StartDate, Duration and Calendar) should be in sync with the report data populated. The report data is generated for the duration specified in Plan Analysis and the duration for which the Store SKU Projections is processed.

The property in the Plan Analysis if we select Calendar display date as 'Beginning of time period' then the 'On Hand' column in this report shows 'Begin on Hand' and if it selected as 'End of time period' and Store SKU Projections process is ran then we show 'End on Hand' in the same column.

1. Click Inventory Plan from the Solution Navigation pane.
2. Select a value from the Search drop-down list and click Go .

