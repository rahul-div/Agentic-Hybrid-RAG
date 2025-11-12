## 0.661 Process scheduled supplies

While processing the scheduled receipts and firm plan orders, depending on the specified valid production method and effective co-product production yield quantity, its co-product plan orders are created.

Note : Do not import the scheduled receipts for the co-products to avoid the duplicate supply for coproducts.

- l If the co-product plan order created is associated with a firm planned order, then PlanOrder:CoProdOrderType = 2 - CoProduct order - Firm planned order.
- l If the co-product plan order is associated with a scheduled receipt the PlanOrder:CoProdOrderType = 3 - CoProduct order - Scheduled receipt.
- l If the ActionAllowedSW is not checked for the scheduled receipt and/or firm plan order, then the co-product PlanOrder:SchedDate is populated as the primary PlanOrder:SchedDate.
- l If the actionallowedsw is checked, then the co-product PlanOrder:SchedDate is populated as the primary PlanOrder:RevisedDate.

Note : When the ActionAllowedSW is selected for the scheduled receipt or firm plan order, then the action (Push/Pull/Cancel) recommended by the order pegging process is based on the requirement of the scheduled receipt or firm plan order for the primary item only.

Thus, if the firm plan order or scheduled receipt for the primary item is not pegged to any of the demands, the action on that scheduled receipt or firm plan order is set as Cancel, even if the co-product plan order created for a scheduled supply is pegged to the demands. The same is applicable for Push and Pull actions as well. If the scheduled receipt or firm plan order is recommended for an action (Push/Pull/Cancel), then co-product plan order pegging to the demands are checked before acting on the recommendations.

