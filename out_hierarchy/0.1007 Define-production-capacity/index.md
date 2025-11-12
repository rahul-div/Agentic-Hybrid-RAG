## 0.1007 Define production capacity

Production capacity constraints are modeled on production methods, production steps, and production resources. Production methods consist of zero or more production steps. If the production methods do not have any production steps with valid resources, the production methods do not model any production capacity constraints. Such production methods, therefore, model only material constraints, which consist of the production method lead time and lot size.

Production methods use one of the following loading options:

- l Variable loading: A variable loading production method consists of production method steps where the loading is rate-based and does not have a specified lead time for loading. The size of the order and the available capacity on the resources determine the length of run of the production orders on these production methods. These production methods are modeled by setting the value in the ProductionMethod:LoadOpt column to 1.
- l Fixed loading (load at start): A fixed loading production method consists of production method steps that have a specified load time. The overall lead time of the production method is the sum of total sequential lead time of all the production method steps. The production method step can be rate based but the length of the run of the production orders on these production methods does not change. In case of capacity constraint within the lead time, the size of the order is reduced to suit the capacity constraint within the lead time. The production orders are loaded closer to the beginning of the scheduled date - lead time of the order. These production methods are modeled by setting the value in the ProductionMethod:LoadOpt column to 2.

- l Fixed loading (load at end): A fixed loading (load at end) production method is similar to fixed loading (load at start) production method. The only difference is that the production orders are loaded closer to the end of the lead time of the order. These production methods are modeled by setting the value in the ProductionMethod:LoadOpt column to 3.
- l Bucketed variable loading: A bucketed variable loading production method is similar to variable loading production method. The difference is that there are multiple sequential steps in the production methods. In the bucketed variable loading production method, the load of the earlier steps is dependent on the load placed on the last step in a bucket. This allows the multiple sequential steps to be loaded with an overlap. These production methods are modeled by setting the value in the ProductionMethod:LoadOpt column to 4.

Each production step specifies a rate at which it consumes the associated resource. To set the rate at which SKU quantities are manufactured, for each unit of resource populate ProductionStep:ProdRate. The total resource load for an order depends on the size of the order.

To model a production step to consume a fixed resource quantity for each order irrespective of the size of the order, populate ProductionStep:FixedResReq.

Production steps can be configured in the following ways on a production method:

- l Sequential loading
- l Parallel independent loading
- l Parallel dependent loading

See ProductionStep:NextStePTiming.

The Calculate Master Plan process employs the backward loading for constraining a new manufacturing order. In backward loading, the orders are loaded from the last step to the first step. The Calculate Master Plan process employs the forward loading for constraining the scheduled receipts and firm plan orders. In forward loading, the orders are loaded from the first step to the last step.

