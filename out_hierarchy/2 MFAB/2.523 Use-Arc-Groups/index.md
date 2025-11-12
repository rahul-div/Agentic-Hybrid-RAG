## 2.523 Use Arc Groups

An inventory balance constraint is created for each buffer for each time period. A corresponding inventory carryover variable is created to link the constraints. There are several such arcs, each with some finite upper bound, that are used to implement varying safety stock levels or bands. Even simple minimum and maximum safety stock levels are internally represented as bands. Until some of the bands become important due to solving the related objectives, the presence of many such parallel arcs can make the problem degenerate and so degrade performance of the solver.

If the Use Arc Groups option value is True , the solver manages each set of parallel carryover variables such that only one is effectively active at any time. This causes the quantity based safety stock variables to be hard fixed to 0 for all objective levels prior to the Respect minimum safety stock quantity objective. For objectives after this objective, the safety stock variables are set to the expected safety stock bounds.

Default:

True

