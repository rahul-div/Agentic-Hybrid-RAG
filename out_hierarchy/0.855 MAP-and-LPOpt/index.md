## 0.855 MAP and LPOpt

There are two Date Sensitive Inventory (DSI) workflows:

- l LPOpt MAP Shelflife workflow : In this workflow, MAP meets the demand with existing supply, such as Inventory, SchedRcpts, and so on based on the SKUPerishableParam:MinShelfLifeDur (remaining shelf life) of a SKU. After this LPOpt carries out the fresh supply planning for the remaining demands based on SKUPerishableParam:ShelfLifeDur.
- l LPOpt workflow : This is the normal LPOpt workflow. Enter the same SKUPerishableParam:MinShelfLifeDur value for all SKUs of the same item. Enter the same SKUPerishableParam:ShelfLifeDur value for all the SKUs of the same item. For an item at a location other than a plant do not model SKUPerishableParam:ShelfLifeDur less than what is modeled at the plant. If an item is manufactured at multiple plants, enter the same SKUPerishableParam:ShelfLifeDur for all Plants.

When planning, if different values of SKUPerishableParam:MinShelfLifeDur of the same item are encountered, the maximum of these values is considered. Similarly different values of SKUPerishableParam:ShelfLifeDur of the same item are encountered, the minimum of these values is considered.

Note : LPOpt does not calculate PlanArriv:ExpDate. Integration with Fulfillment is required to calculate ExpDate on plan arrivals.:

When the LPOpt solver is used, if the demands placed on a perishable item belong to a layer in which the Maximize independent demand satisfaction for layer objective (or any other objective) is at a higher level than the Respect shelf life objective, the shelf life of the item may not be respected when planning the supply for the demands.

Note : The ConsiderMapLpShelfLifeWorkflowSw field of the SRE\_NODE\_CONFIG\_PROPS table in the WWFschema determines which workflow must be followed for Date Sensitive Inventory.

