## 2.582 Obj1 Method

The option value specifies the optimization method that is used to solve the first objective; after that the LP Method option value is used.

Note : When each objective is defined using the Define Optimization Goals page, an LP method to solve the objective is specified in the LpMethod field; the method specified with the objective overrides the Obj1 Method option value.

You can select one of the following option values:

- l Primal : The Primal simplex method is used to solve the objective

- l Barrier : The Interior point method with dual crossover is used to solve the objective

- l Dual : The Dual simplex method is used to solve the objective

Default: Primal

