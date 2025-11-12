## 0.1160 SPARQ

The SPARQ pegging process supports this feature.

Demand Group is mandatory to define a Forecast. If there is no DmdGroup defined in FcstOrder table then a dummy record with FORECAST as DmdGroup should be added. This DmdGroup should also be added to Cust table so that it is considered in the customer hierarchy for Agile Workbench.

