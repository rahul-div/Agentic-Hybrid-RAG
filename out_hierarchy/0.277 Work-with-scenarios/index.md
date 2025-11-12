## 0.277 Work with scenarios

Scenario Manager allows you to work with scenarios. In some SCPO applications, you can work in either of two modes, Live or Scenario. In Live mode, any changes you make are applied directly to the main or primary tables in the database. Scenario mode allows you to perform what-if simulations by changing data in separate copies of tables in the database that do not impact the live tables. Working in scenario mode, you can save the scenarios and return to them repeatedly. However, you cannot commit changes to the database.

While in scenario mode, you cannot perform add, edit, or delete actions to data rows in tables, if any of the following is true:

- l The table name is DepDmdStatic.
- l You are in a read-only scenario.
- l You are in a scenario mode, but the current table is not loaded into the scenario.
- l You do not have appropriate permissions to add, edit, or delete the current table.

