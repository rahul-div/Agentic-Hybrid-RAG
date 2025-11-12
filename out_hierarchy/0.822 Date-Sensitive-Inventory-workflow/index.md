## 0.822 Date Sensitive Inventory workflow

DSI sets the expiration date for the supply of perishable SKUs only. To define an item as perishable, set Item:PerishableSw to 1 and set perishable parameters in the SKUPerishableParam table. The parameters are used to determine unusable SKUs and expiration dates.

Note : The perishable switch is set on the items but perishable parameters are set on the SKUs of the item.

The DSI workflow is as follows:

Controlling Parameters

ShelfLife Dur

..

MinShelfLifeDur

- l Define DSI inputs such as the perishable parameters and demands (Fulfillment).

Key Inputs

- l The planning process plans the supply with the expiration date by considering the forecast order (converted from plan shipments of Fulfillment) expiration date and other independent demands (with replenishment type 4 or 5) by considering their requirement expiration date.
- l The planning results and exceptions are published.

SKUs from JDA

Supply with unusable and

Note : When editing the planned orders from Master Planner Workbench, expiration dates are considered and modified if necessary.

<!-- image -->

