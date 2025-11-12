## 0.799 Single supply in a coverage duration for a supply method

There can be many supplies (minimum order quantity and incremental order quantity) created within the coverage duration for a SKU because the Calculate Master Plan process processes one demand at a time and creates the requisite supply. However, when publishing all supplies for a SKU, for a supply method, all supplies within a coverage duration are aggregated to a single supply on a scheduled date. The single supply's scheduled date is the corresponding coverage duration start date.

Irrespective of the resource loading end date for the supplies within a coverage duration, the single supply that is created has the corresponding coverage duration start date as the scheduled date. Therefore, resource loading can be between the coverage duration.

In the Plan Analysis workbench, only one supply is displayed for a particular coverage duration for a SKU and for a supply method at the start date of the coverage duration.

