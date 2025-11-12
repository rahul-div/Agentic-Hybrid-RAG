## 0.1503 Example

Consider the raw material(RM) is manufactured to an intermediate component (INT) and then the intermediate component is to a finished good (FG). INT is marked with SKUDemandParam.CCPSw =1. There is a forecast of 100 units at the INT SKU, and customer order of 60 units at the FG SKU.

Due to capacity constraint, 80 units of supply is created at the INT SKU. There is a downstream customer order at FG SKU of 60 units that consumes the supply from the INT SKU. So, the forecast order at the INT SKU has a FcstOrder:ConsumedQty =60, FcstOrder:Qty =40, and FcstOrderStatus:SchedQty =20. Thus, the forecast is netted out.

