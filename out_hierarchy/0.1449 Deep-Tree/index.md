## 0.1449 Deep Tree

Supports Optimize Production Changeover process.

MAP and LPOpt

Do not support this method of campaign planning.

Optimize Production Changeover process page

Use this page to set options and to run the Optimize Production Changeover process. This process can be run in two modes: Evaluate and Optimize.

- l Evaluate mode : In Evaluate mode, the process evaluates the ResLoadDetail (load details on resources) and provides analysis and information on the production families that are loaded on a resource on a specific date. In Evaluate mode, the Optimize Production Changeover process writes output information to the PRODUCTIONFAMILYLOAD table only.
- l Optimize mode : In Optimize mode, the process (while respecting various business rules) groups the ResLoadDetail records based on the production families for optimum utilization of the resource, to reduce overall changeover capacity loss over the planning horizon. In Optimize mode, the Optimize Production Changeover process writes output information to the PRODUCTIONFAMILYLOAD and PRODUCTIONFAMILYSKULOAD tables.

The planning horizon starts from the Start Date to Duration defined in this page.

