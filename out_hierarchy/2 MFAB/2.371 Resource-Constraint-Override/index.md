## 2.371 Resource Constraint Override

Select one of the following values in the Manufacturing , Transportation , Inhandling , Outhandling , and Storage fields to specify the capacity constraints on the manufacturing, transportation, in-handling, outhandling, and storage resources.

- l Hard : Irrespective of the Res:CheckMaxCap value, the Generate Master Plan (LpOpt) process does not overload the resource.
- l Off : Irrespective of the Res:CheckMaxCap value, all constraints are ignored and the Generate Master Plan (LpOpt) process generates a capacity unconstrained plan.
- l None : The Generate Master Plan (LpOpt) process constraints the resource, based on the Res:CheckMaxCap value.
- l Flexible : Irrespective of the Res:CheckMaxCap value, the Generate Master Plan (LpOpt) process considers the resource to be a flexible resource with infinite capacity. To generate supply, the process first tries to prebuild by utilizing earlier capacity and if unsuccessful it overloads the flexible resource.

Note : The Flexible option is not applicable to a Storage resource.

