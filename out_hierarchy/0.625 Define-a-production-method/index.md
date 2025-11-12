## 0.625 Define a production method

Production involves manufacturing a SKU (an item at a location).

Step

BOM

Supply

Method

<!-- image -->

To define a production method, populate the following tables:

- l ProductionMethod: Defines the production methods associated with a SKU. In this table, define a unique row entry for each item, location, and production method combination. Each production method has a BOM number associated with it.

To represent the minimum, increment, and maximum lot sizing parameters for a production method, populate the ProductionMethod:MinQty, IncQty, and MaxQty columns respectively. To represent the lead time for a production method, populate the ProductionMethod:LoadOpt and ProductionMethod:LeadTime columns. The production calendar (ProductionMethod:FinishCal) ensures that a plan order created using this production method is complete on the specified date and time.

Note : Maximum lot-sizing is applicable only for the Deep Tree solver in ESP.

- l ProductionStep: Defines steps in a production method and associates a resource with each step. For information on constraining a resource, see Define capacity constraints.

A production method can have multiple steps. ProductionStep:StepNum defines the sequence of a production step in a multi-step production method. ProductionStep:NextStepTiming defines the timing relationship between a resource defined in a production step and a resource defined in the next step.

- l BOM: For more information, see Define a BOM.

If a BOM component is consumed in an intermediate step, and if an alternate production method is defined and the primary and alternate production methods consume the same BOM component (Subord SKU), model two separate BOMs and assign it to the production methods.

For example, model BOM, ProductionMethod, and ProductionStep as follows:

