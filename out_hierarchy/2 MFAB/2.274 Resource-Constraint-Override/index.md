## 2.274 Resource Constraint Override

The Inhandling , Outhandling , InOuthandling (for LPOpt solver), Manufacturing , and Transportation settings determine how the Calculate Master Plan process enforces capacity constraints on each kind of resource. The following options can be set for each setting:

- l None : The Calculate Master Plan process respects the value which is set in the Res:CheckMaxCap column.
- l Hard : The Calculate Master Plan process considers the capacity for this resource to be constrained and will never produce a plan that over commits this resource.
- l Soft : The Calculate Master Plan process considers the capacity for this resource to be constrained, though Master Planning is allowed to generate a plan that exceeds the capacity of this resource. However, the system will generate an exception if the resource is over-committed.
- l Off : The Calculate Master Plan process does not enforce any capacity constraints on the resource even if the value is specified in the Res:CheckMaxCap column.

See Set capacity constraints.

