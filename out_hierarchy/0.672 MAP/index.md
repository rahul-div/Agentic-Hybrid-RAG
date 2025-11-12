## 0.672 MAP

Supports modeling of co-products using the ProductionYield table.

To model a primary item that must not be produced because the yield is zero, do the following:

1. In the esp.opt file, set the allow\_zero\_yield\_flow flag to TRUE .
2. In Cal, define a Yield calendar (Cal:Type is 16 ).
3. In CalPattern, define a pattern for this Yield calendar.
4. For this calendar, in CalAttribute:Atrribute enter 25 - Yield Adjustment Factor and in the corresponding CalAttribute:Value enter 0 .
5. In ProductionYield:YieldCal, enter this calendar name to associate this calendar with a production method for the primary item.

If the yield of a primary item is zero for a time period, it does not ensure that the associated co-product is not produced in that period. Therefore, in scenarios where the co-product is produced only using the primary item's production method, the co-product is still produced in the period where the primary item's yield is zero, if there is a demand for the co-product. In this case, the records in DepDmdStatic and ResLoadDetail are created for the co-product. If the requirement is to not produce the co-product when the primary item's yield is zero, explicitly enter the yield for the associated co-product as zero.

