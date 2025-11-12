## 0.622 LPOpt

Supports ICMP.

In this mode LPOpt tries to pre-build and if pre-build fails, it overloads a resource.

At times, an alternate resource that has a higher efficiency than the primary resource is overloaded. To specify that only the primary resource must be overloaded in the ICMP mode regardless of the efficiency of the resource, when you define the objective set in the Define Optimization Goals page, you can use the Minimize normalized overload on flexible resources objective.

If the primary path is the most efficient path and the Minimize normalized overload on flexible resources objective is used in the objective set, the objective removes the bias towards the efficient path and the solver will still overload the resource in the primary path.

When there are lead time differences in the primary and alternate paths, to ensure that in the smart ICMP mode only the primary resources are overloaded even when the primary path is long, the objective set should contain the following order of objective levels:

- l Minimize normalized overload on flexible resources : The Order By field value must be None to specify that no time weightage is applied to the objective.
- l Minimize usage of alternate operations, subordinates and resources
- l Minimize normalized overload on flexible resources : You can select an appropriate Order By field value to assign a time-weightage to the objective.

Turn off capacity constraint to generate an unconstrained plan An unconstrained plan is used to determine the following:

- l True capacity constraints in a master plan.
- l Capacity necessary to meet all demands on time.

You can set the Res:CheckMaxCap field value to 3 (Off) to ignore all constraints on a resource and generate a capacity unconstrained plan.

