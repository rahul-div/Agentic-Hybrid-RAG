## 0.1386 Exact network 4 - Forward propagation

In this method of exact network creation, the default method of creating buckets is applied to the most upstream SKU. In the downstream SKUs, the buckets are created as follows:

- l A bucket is created on the plan start date.
- l The lead time of an operation on the upstream SKU is added to the upstream bucket and corresponding buckets are created.
- l If there is an inventory supply, a bucket is created on the day the inventory arrives. The lead time of an operation on the SKU at this level is added to this bucket and a corresponding bucket is created for the further downstream SKUs.
- l If there are scheduled receipts, work in process quantities, vehicle load shipments, and firm plan orders, buckets are created on dates when these supplies are released into the supply chain.
- l If there is a demand placed for this SKU, a corresponding bucket is created on the demand due date (CustOrder:ShipDate and FcstOrder:NeedDate).

Note : If a lateness tolerance is defined for the demand, buckets are not created accounting for the lateness tolerance.

- l Though material is available early, because of propagating an event downstream by considering the lead time of operations, the gap between the bucket when the material is available and the next downstream propagated bucket can be large. Additional time buckets (fill-ins) are created to fill these gaps. The fill-ins are created by using the default time buckets to provide additional opportunities for consumption.

Note : The method of exact network creation does not respond to events such as safety stock changes.

In this method of exact network creation, all events (such as production, inventory addition, and supply consumption) are only propagated forward. Due to this, there can be situations where the supply available is stored as inventory till the consumption bucket.

