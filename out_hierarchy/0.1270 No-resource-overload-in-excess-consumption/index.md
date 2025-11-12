## 0.1270 No resource overload in excess consumption

This feature ensures that the manufacturing resources are not overloaded and do not violate the capacity while consuming excess. This is controlled by OverloadResWhileConsumingExcess property in SRE\_NODE\_CONFIG\_PROPS. When this property is set to true, the manufacturing resources are overloaded while consuming excess. If this property is set to false, the manufacturing resources are not overloaded while consuming excess. By default this flag is set to true. This feature works as follows:

- l Hard constraint resources respect the global property OverloadResWhileConsumingExcess (if set to false ) but soft or off constraint resources are overloaded irrespective of the property setting.
- l The bulk is wasted because of not overloading the parent item resources and/or if other subordinate material is not available. This wasted bulk is consumed by the subsequent demands.
- l When the bulk is wasted, an alert or exception is created under SKU exception.
- l If the bulk is not consumed completely/partially by the parent items, scheduled Receipts/Firm plan orders at bulk is wasted.
- l If any SchedRcpts on parents are brought up with ImpResLoadDetail, which does not align with bulk SchedRcpts, waste quantity is reported on SchedRcpts, and Firm plan order/plan order.
- l There are projections in plan analysis for SchedRcpts/Firm plan order/plan order waste quantity and total waste quantity.
- l Waste quantity is deducted from the Projected on-hand in plan analysis.
- l This feature works for Need Date and Volume Excess consumption rules.

