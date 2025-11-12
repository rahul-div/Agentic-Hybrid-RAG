## 0.823 Parameters to model Date Sensitive Inventory

- l Specify DSI and Non-DSI items : You can specify an item as date sensitive by setting Item:PerishableSw to 1. The DSI logic is not applied to the SKUs of a perishable item whose perishable parameters are not specified in SKUPerishableParam. In such cases, an exception is generated and the SKU is considered as non-perishable.
- l Set shelf life duration : You can set the shelf life duration for an item in SKUPerishableParam:ShelfLifeDur. Expiration date is calculated based on the shelf life of a SKU. The quantity of expired supply can be viewed in SKUProjStatic:ExpOH.
- l Set freshness requirement : Freshness requirement is the remaining shelf life that a perishable item must have by the time it reaches the consumer. You can specify the freshness requirement in SKUPerishableParam:MinShelfLifeDur. When planning, the supply is considered as unusable before its expiration depending on the minimum shelf life duration specified. As soon as supply is not considered fresh, it becomes unusable.

The unusable date is calculated as the difference between the Expiration Date and the Minimum Shelf Life Duration.

The quantity of unusable supply can be viewed in SKUProjStat:UnuseOH.

For example, a bottled flavored milk has a shelf life duration of 90 days, so starting from the current date it will expire on the 91st day. If the minimum shelf life (freshness requirement) duration is two days, the product is unusable from day 89. The minimum shelf life or freshness requirement is the time required by a consumer to consume the product. The product should be fresh enough until it reaches to consumer in order to consume it. Depending on the minimum shelf life duration, supply becomes unusable and is not considered in planning.

- l Set up obsolescence : The unusable and expired frozen scheduled (scheduled receipt, vehicle load line, purchase orders) or firm supply (firm planned order, firm planned purchase, firm plan arrival) is not considered when planning.

For example, a scheduled receipt is scheduled (SchedRcpts:SchedDate) on 1st April. It has an expiration date of 30th September. The SKU has a MinShelfLifeDur of 10 days, so the SKU requires a minimum of ten days of freshness to consume. Therefore, it is unusable after 20th September (if no demand consumes it on or before 20th September). The date for SKUProjStat:UnuseOH is calculated as expiration date - MinShelfLifeDur.

- l Expiration dates : The expiration dates are of two types, derived expiration date and expiration date taken from outside sources or external legacy system. The derived expiration date is calculated by the system for the planned supply (production or planned orders). The expiration date is taken from outside sources for the frozen or scheduled and firm supplies (scheduled receipts).

