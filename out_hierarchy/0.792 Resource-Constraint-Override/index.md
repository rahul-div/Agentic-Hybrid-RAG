## 0.792 Resource Constraint Override

If RegroupBatchSKUs and RespectResConstraint properties are set to 1 then the Inhandling, Outhandling, Manufacturing, Transportation and Storage settings determine how the Compute Connected Network (CCN) process utilizes capacity constraints on each kind of resource to connect or separate the SKUs. The following options can be set for each setting:

- l None : The Compute Connected Network process respects the value which is set in the Res:CheckMaxCap column.
- l Hard/Flexible : The Compute Connected Network process considers the capacity for this resource to be constrained and will combine the SKUs together sharing this resource.
- l Soft/Off : The Compute Connected Network process considers capacity for this resource to be unconstrained and will not combine the SKUs together sharing this resource.

