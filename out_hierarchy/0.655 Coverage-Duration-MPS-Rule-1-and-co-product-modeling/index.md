## 0.655 Coverage Duration (MPS Rule-1) and co-product modeling

When MPS Rule is coverage (1) for the primary SKU, then the plan orders within a coverage duration for a production method of the primary SKU are aggregated to a single plan order. Similarly, its co-product plan orders are aggregated to a single plan order irrespective of the co-product SKU's MPS Rule. However, more than one plan order can be visible within a coverage duration. The co-product SKU always follows the primary SKU's defined MPS Rule. For more information, see Coverage duration conceptual section.

The Primary SKU and Co-product SKU must have the same MPS rule. However, if they have different MPS Rules (for example, Coverage for Primary SKU and Lot for Lot for Co-product SKU, or vice-versa), as mentioned previously, the co-product SKU and its plan orders follow the primary SKUs' MPS Rule.

When the primary SKU's MPS Rule is 1 (Coverage), its co-product plan orders are aggregated based on the primary plan order, even though co-product SKU has MPS Rule as 3 (Lot for lot). The aggregated coproduct plan order has PlanOrder:CovDurSchedDate as 1/1/1970.

Note : For a SKU, plan orders that refer to different production methods are not aggregated.

