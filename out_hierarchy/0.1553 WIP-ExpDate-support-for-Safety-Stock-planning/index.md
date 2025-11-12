## 0.1553 WIP ExpDate support for Safety Stock planning

In the safety stock planning, when the lots that are pegged to MinSSQty are expired, the SPARQ will trigger a new ask for the expired quantity. The expired quantity is created on the expired date to meet the profile based safety stock which is modeled in the SKUEffInventoryParam.MinSSQty.

Additionally, the following two new measures are created to support the SS Planning with Expiring WIP. For more information on measures, see Material Summary view.

- l ExpOH: Specifies the number of SKUs that are expired on a particular day.
- l UnUsedOH: Specifies the number of SKUs that can be used in a day based on the MinShelfLifeDur that is modeled in the SKUPerishableParam table.

UnUsedOH date = ExpDate - MinShelfLifeDur

UnUsedOH measure (sku) = expired quantity on ExpDate

Note : UnUsedOH date is internally calculated by SPARQ solver. MOVEIN with Attributes is not supported for this release.

