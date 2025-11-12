## 0.1474 MAP Smart Unconstrained Planning

The smart unconstrained planning helps to find out the true constraints in a master plan. This kind of a plan is important in helping a planner to find out the amount of material and capacity that needs to be sourced to meet all demands on time.

To enable the feature, perform the following steps,

1. In the Generate Master Plan (MAP) process page, select the Smart unconstrained plan check box. In the Resource Constraint Override section, all Resources (Manufacturing, Transport, In Handling, and Out Handling) are specified as Flexible .
2. Modify the Resource Constraint Override option value for the Resources that you want to be hard constrained or whose check max capacity value must be Off .

If the Smart unconstrained plan check box is selected and the Resource Constraint Override option in None , the check max capacity value specified in the database for the resource is used during planning.

For example, consider a SKU RM-at-Plant (infinite supply SKU). The SKU is manufactured into FG using two alternate paths. The primary path production method is PROD1 , it is a single step production and the associated resource is R1 (CheckMaxCap is Flexible), the production rate is 1 and it has a daily capacity of 100 units, and the production duration is one day. The alternate path production method is PROD2, it is a single step production and the associated resource is R2 (CheckMaxCap is Flexible), the production rate is 1 and it has a daily capacity of 100 units, and the production duration is one day. There is a customer order of 2000 units on Day 10 , the maximum early duration is 4 days and the max late duration is zero days. If the master plan is generated in the smart unconstrained plan mode, MAP first generates a constrained plan and if the demand is unmet , MAP plans the unmet quantity in the

unconstrained mode. In the example, the plan can generate 100 units of FG just-in-time and by prebuilding on the primary path it can make 400 units as the maximum early duration is 4 days. Therefore, in the constrained mode it can make 500 units in the primary path and 500 units in the alternate path. 1000 units of the customer order is met in the constrained mode and the rest 1000 units of unmet quantity is planned in the unconstrained mode by overloading the primary path. In the ResLoadDetail table, the resource quantity for R1 from Day5 to Day8 (for each day) is 100 units and on Day9 it is 1100 units. The resource quantity for R2 from Day5 to Day9 (for each day) is 100 units.

During the smart unconstrained planning, a resource can be overloaded only if it is a flexible resource and only the (flexible) resource in the primary path can be overloaded.

Material constraints and smart unconstrained plan

During the smart unconstrained plan run, by default all materials are considered to be hard constrained. Infinite supply SKUs are considered to have infinite supply. In SRE\_NODE\_CONFIG\_PROPS , if the AllSuppCalMatFlexible property is ON , a SKU constrained by an attached Supply Inventory calendar, is considered flexible. In this case, during the smart unconstrained plan run, for the unmet demand quantity the SKU is considered to have a supply above what is specified by the Supply Inventory Calendar.

If a production rate calendar is attached to a production step, the time-phased values specified are taken as the effectivity period. An unconstrained plan run can violate the build ahead limit and plan till the beginning of the first effective period. There will be one day of production in the previous effective period (production happens by considering one day as the build ahead limit).

