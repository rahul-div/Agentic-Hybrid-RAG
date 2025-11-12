## 0.1541 Process details:

The SPARQ solver internally uses Attribute Based Planning to support DSI. The following points describes the behavior of the feature:

RM1

EXPDATE:- 16-

08-2022

RM2

EXPDATE: - 18-

08-2022

RM3

EXPDATE: - 16-

08-2022

RM4

EXPDATE: - 14-

08-2022

INTI

EXPDATE: - 16-

08-2022

- l For every demand, Plan Date + MSL is the value for a special date attribute during the demand planning. The Plan Date for JIT planning is the Due date and for delay demand it is the Due Date + Lateness. R1 MIN( EXPDATEINT1, EXPDATEINT2) FG@Plant
- l The Attribute Based Planning checks at every level whether the demand attribute value is less than or equal to the expiry date set on the WIP lot and chooses the lot only if this condition is satisfied or if WIP lot does not have any expiry.
- l The expiry date by default is inherited to all the downstream plans (PlanOrder, PlanArriv) based on the expiry of the WIP used. INT2 08-2022
- l If there are multiple Subords with expiry, the minimum value is used as the expiry for the downstream plan. This is typically used in Kitting use cases.
- l The expiry dates are exported to the respective ExpDate columns in the output plan tables

The following are examples that describe the logic clearly.

<!-- image -->

In the above supply chain model, WIPs are available at Inventory Level and ExpDate can be enabled by updating the RM, Intermediate Expiry Date in the mentioned column. Solver will consider ExpDate of the available WIP and apply logic as WIPEXPDATE &gt; (Need Date+ MinShelfLifeDur) at JIT.

In case of Demand Delay due to capacity or other constraints, Dynamic Shelf Life Date Attribute will be dynamically set as Demand Ask Date during the planning and logic will be as WIPEXPDATE &gt; (DemandAskDate + MinShelfLifeDur).

