## 2.140 Supported source models

The following are the supported source models for UDCs and UDFs export:

| SSOURCEMODEL   | SCPO Table                              | SCP MODEL      |
|----------------|-----------------------------------------|----------------|
| SUPPLYMETHOD   | PurchMethod, ProductionMethod, Sourcing | OPERATION      |
| SKU/RES        | SKU, Res                                | BUFFER         |
| SKU/RES PLAN   | Not supported                           | BUFFER_PLAN    |
| DEMAND         | CustOrder, FcstOrder                    | ITEM_REQUEST   |
| SCHEDSUPPLIES  | SchedRcpts, VehicleLoadLine             | OPERATION_PLAN |

