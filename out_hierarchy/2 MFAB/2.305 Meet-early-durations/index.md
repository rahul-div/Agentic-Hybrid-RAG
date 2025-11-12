## 2.305 Meet early durations

Enter a time period in days in the Duration field. This value specifies a limit on how early than the demand order need date can ESP meet the order. This specifies that if a supply cannot be produced just in time, the supply can be provided early, limited by the value defined here. This specifies that if a supply cannot be produced just-in-time, whether the supply can be provided early, limited by the value defined here. If the Override option is selected, the Generate Master Plan (MAP) process overrides the CustOrder:MaxEarlyDur and FcstOrder:MaxEarlyDur values with the values specified in the Duration fields. If the Override option is selected for Stock Order, the Generate Master Plan (MAP) process does not consider the SKUEffInventoryParam:MinSSQty and SKUEffInventoryParam:SSCovDur values during stock order planning.

If the Override option is not selected, the Generate Master Plan (MAP) process uses the Duration field values when any of the following values are not defined in the database:

- l FcstOrder:MaxEarlyDur
- l CustOrder:MaxEarlyDur and CustOrderHeader:MaxEarlyDur

