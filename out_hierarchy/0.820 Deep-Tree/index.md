## 0.820 Deep Tree

The planning process calculates the expiration date of a production or planned order. The calculation of the expiration date on the supply (planned orders) for the planned shipment demands is taken from Fulfillment. Planned shipment demands and the expiration date are converted into forecast orders with the same expiration date as that of planned shipment demands (that is, distribution planning and deployment by Fulfillment and production and procurement planning by ESP).

If you are using only ESP, distribution planning is also performed by ESP. In this case, expiration dates are also calculated on the plan arrivals apart from production or plan orders by ESP. See Calculate Plan Arrivals in DSI.

Shelf life parameters of a SKU are considered when deriving the expiration date and freshness requirement of a planned order.

The ability to define date sensitive inventory (DSI) helps to:

- l Maintain the freshness of items
- l Reduce the inventory of perishable items
- l Track and minimize perishable item waste
- l Improve customer service

Defining date sensitive inventory also helps to calculate the usable date and expiration date of the supply of a SKU by considering its shelf life parameters.

rierequisite

Manufacturing Plant

SKU:Replen Type = 4

DSI works with Fulfillment, but Fulfillment does not support the expiration date on the constrained production or planned order (manufactured supply planned by the system).

The plan shipment demands created by Fulfillment (SKU:ReplenType is 4) are converted into forecast orders for the supply to be planned by ESP. The forecast orders that are converted from the plan shipments have the expiration dates of the respective plan arrivals. DSI creates the supply with an expiration date on or after the respective forecast order expiration date.

