## 0.663 SplitOrderSw functionality

While using the inventory visibility feature, if (ProductionMethod:SplitOrderSw) is selected (set to 1), the co-product plan orders are split along with primary plan orders depending on the co-product production yield on the scheddate of the plan order. This is because while creating the primary and coproduct plan orders, the primary production yield and co-product yield considered is of PlanOrder:SchedDate. If a plan order loading is spanned over a period of time where the co-product yield is different, then there is a co-product plan orders split in different buckets by primary plan order resource load and co-product production yield on the schedule date of the original plan order and not the respective spilt plan order.

The PlanOrder:PrimarySeqNum for the split co-product plan order is the same and is populated as the PlanOrder:HeaderSeqNum of the primary plan order.

