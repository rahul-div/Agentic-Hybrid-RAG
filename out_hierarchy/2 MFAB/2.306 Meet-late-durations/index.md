## 2.306 Meet late durations

Enter a time period in days in the Duration field. This value specifies a limit on how late than the demand order need date can ESP meet the order. This value is used only if supply cannot be produced on time and cannot be produced early also. If the Override option is selected, the Generate Master Plan process overrides the CustOrder:MaxLateDur and FcstOrder:MaxLateDur values with the values specified in the Duration fields. If the Override option is not selected, the Generate Master Plan process uses the Duration field values when any of the following values are not defined in the database:

- l FcstOrder:MaxLateDur
- l CustOrder:MaxLateDur and CustOrderHeader:MaxLateDur

