## 0.1069 Edit Plan Orders through Master Planning Workbench

While performing an Edit action from Master Planning Workbench (for example, moving a plan order from one time bucket to another) the production rate (ProductionStep:ProdRate) could change over the period of time due to different effectivity (ProductionStep:Eff). That is, the different production rates in a bucket where current plan order load is and in a bucket where the user tries to move. In this scenario, Plan Order load on the resource is placed by accounting the change in the production rates, if any. The corresponding SKU Load is also updated accordingly.

Similarly, instead of Move action, all other actions, such as Add, Firm, Unfirm, and Edit (Reduce/Increase), consider the change in the production rate, if any.

SPARQ

Supports time phased production rates using the ProductionStep:ProdRateCal field.

