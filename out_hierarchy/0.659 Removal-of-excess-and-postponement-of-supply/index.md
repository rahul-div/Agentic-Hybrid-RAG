## 0.659 Removal of excess and postponement of supply

While eliminating the excess supply, the plan order is removed entirely or reduced depending on the excess on primary as well as the co-product plan orders. For example:

- l A plan order is entirely eliminated only if there is an excess entirely on both the primary and coproduct plan orders.

- l A plan order is reduced if there is some excess quantity on the primary and co-product plan orders. It is reduced by the minimum excess among primary and co-product plan orders, depending upon the production yields.
- l If there is an excess on the primary plan order but no excess on the co-product plan orders, or an excess on the co-product plan order but no excess on the primary plan order, then the plan orders are not eliminated or reduced.

Plan orders are postponed only if both the primary and co-product plan orders are postponed to the same point in time in the entire quantity. For example:

- l If any of the primary or co-product plan orders cannot be postponed, no plan order is postponed.
- l If the primary plan order or co-product plan order cannot be postponed to the same point in time, then they are postponed to the minimum excess point in time among the primary and coproduct plan orders.
- l If the primary yield or co-product yield or the primary-co-product relationship changes in the bucket where the plan orders are to be postponed, the plan order is not postponed and the following exception is generated in the SKUException table. (6408: Existing supply on SKU cannot be pushed to exception date. The production yield on the primary or co-product is changed or relation between primary and the co-products is change).

