## 2.612 Use the Supply and Demand Links Push/Pull/Cancel feature

While assigning supply orders to demand orders, certain supplies may be available before the need date of the demand or may be available later than when the demand needs it. Some demands may not have any pegged supplies at all. The Push/Pull/Cancel feature provides recommendations about the existence of these differences and renders ways to solve them based on the supplies scheduled dates and demand need dates, thereby ensuring an efficient master plan. See Generate Supply and Demand Links.

Note : If you can supply that is pegged to multiple demands, then recommendations can be made to reduce the slack between the supply and demand.

To request a Push/Pull/Cancel recommendation for a firm (firm plan arrival, firm plan order, firm plan purchase) or final supplies (scheduled receipts, purchase orders, and vehicle load lines):

1. On the individual supply's Flexible Editor (PlanOrder, PlanArriv, PlanPurch, SchedRcpt, PurchOrder, or VehicleLoadLine) page, set the ActionAllowedSw to Yes.
2. Specify the Push and Pull threshold (See Generate Supply and Demand Links process page). The recommendations are provided only if the difference in dates between the demand and supply are more than the push and pull thresholds as applicable.

After running the Generate Supply and Demand Links process, the system recommends the following:

- l If the scheduled supplies are earlier than the demand, then a "Push" is recommended.
- l If the scheduled supplies are later than the demand, then a "Pull" is recommended.
- l If the scheduled supplies do not have any demand pegged into them, then a "Cancel" is recommended. Partial cancel can be recommended for supplies where there is not enough demand to peg into the entire supply. Cancel recommendations are usually associated with firm and final supplies.

If an individual supply is linked to a demand that is earlier and to another that is later, no action is recommended.

For each of the recommended supplies, the following columns are updated:

- l Action: The recommended action (Push/Pull/Cancel).
- l ActionDate: The recommended date for the action.
- l ActionQty: The quantity associated with the action.

Note: If scheduled supplies are already revised based on constraints then the revised dates are reflected in the "Revised Date" column of the supply tables.

