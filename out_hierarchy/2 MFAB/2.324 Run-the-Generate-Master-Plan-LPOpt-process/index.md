## 2.324 Run the Generate Master Plan (LPOpt) process

In the LPOpt solver, the representation of a supply chain problem consists of the following parts:

- l Fundamental variables and constraints that define the supply chain structure.
- l Other variables and constraints added only to support additional requirements such as enforcing safety stock limits. These constraints are implemented as soft constraints that can be violated. For each of these constraints a corresponding objective is defined to minimize the sum of violations. Even if the data corresponding to these constraints are defined in the database tables, they are considered when planning only if the corresponding objective is included in the objective set for the process run. Select the objective set considered for a process run in the ObjectiveSet field of the Generate Master Plan (LpOpt) process page. You can use the Define Optimization Goals process page to define an objective set.

