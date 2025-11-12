## 0.1054 Deep Tree

The following build ahead limits are applicable when the loading option is variable or continuous (ProductionMethod:LoadOpt is 1, 4, or 5):

- l Build ahead start limit : A plan order start date cannot be earlier than the Plan Need Date, by the duration specified in ProductionMethod:MaxStartDur. To disable this limit, set ProductionMethod:MaxStartDur to zero.
- l Build ahead finish limit : A plan order scheduled date cannot be earlier than the Plan Need Date, by the duration specified in the ProductionMethod:MaxFinDur. To disable this limit, set ProductionMethod:MaxFinDur to zero.

- l Build ahead offset limit : The time lapse between two sequential steps in a production method cannot be greater than the duration specified in ProductionStep:MaxStartDur. The time lapse is measured from the end of the first step to the start of the second step. To disable this limit, set ProductionStep:MaxStartDur to zero.

