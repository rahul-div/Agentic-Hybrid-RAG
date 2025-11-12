## 2.685 Scenarios

In Enterprise Supply Planning, you can work in two modes:

- l Live mode, which is predefined in the system, applies any changes you make directly to the main or primary tables in the database. The Calculate ATP Projections process can be used in the Live mode only.
- l Scenario mode allows you to perform what-if simulations by changing data in separate copies of tables within the database that do not impact the live tables. Scenario mode is available in the Plan Analysis and Enterprise Supply Planning Workbench tools, Flexible Editor, and all of the processes except Calculate ATP Projections.

In scenario mode, you can save the scenarios and return to them later. However, you cannot commit changes to the database.

While in scenario mode, you cannot perform add, edit, or delete actions to data rows in tables, if any of the following is true:

- l The table name is DepDmdStatic (Dependent Demand Static).
- l You are in a read-only scenario.
- l You are in scenario mode, but the current table is not loaded into the scenario.
- l You do not have appropriate permissions to add, edit, or delete in the current table.

See Work with scenarios

