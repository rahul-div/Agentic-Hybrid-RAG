## 0.669 Move primary plan order

If an existing primary plan order is moved from one time bucket to another within the planning horizon, then the co-product plan orders are also moved accordingly, where the quantities for the co-product plan orders are based on the co-product yields (of the production method being used) and the primary yield effective on the Scheduled Date of a Primary Plan Order (PlanOrder:SchedDate).

Note : If a plan order has to be moved to a bucket in the planning horizon where the yield of the primary item is zero, then the plan order is not moved and the system generates an exception.

