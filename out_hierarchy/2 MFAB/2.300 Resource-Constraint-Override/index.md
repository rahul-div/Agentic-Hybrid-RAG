## 2.300 Resource Constraint Override

Select one of the following values in the Manufacturing, Transportation, Inhandling, and Outhandling fields to specify the capacity constraints on the manufacturing, transportation, inhandling, and outhandling Resources.

- l Hard : Irrespective of the Res:CheckMaxCap value, the Generate Master Plan (MAP) process does not overload the resource.
- l Off : Irrespective of the Res:CheckMaxCap value, all constraints are ignored and the Generate Master Plan (MAP) process generates a capacity unconstrained plan.
- l None : The Generate Master Plan (MAP) process constraints the resource, based on the Res:CheckMaxCap value.
- l Flexible : If the Smart unconstrained plan option is selected, during planning the unmet demand quantity is met by overloading the resource on the primary path.

