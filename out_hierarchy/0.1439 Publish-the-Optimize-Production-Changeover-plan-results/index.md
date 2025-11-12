## 0.1439 Publish the Optimize Production Changeover plan results

You can publish the results of the Optimize Production Changeover process to Enterprise Supply Planning using the Publish Optimal Production Changeover process. Enterprise Supply Planning cannot identify the production family changeover and the loss incurred due to it. In order to constrain Enterprise Supply Planning in terms of changeover loss from one production family to another, the Publish Optimal Production Changeover process is run.

See Use scenario in Optimize Production Changeover and Field descriptions before you run the Publish Optimal Production Changeover process.

The Publish Optimal Production Changeover process uses the ProductionFamily and ProductionFamilyLoad tables as an input from the scenario you select in the FromScenario field of the process page and publishes the results to the Cal, CalData, Res, ProductionStep, and ProductionFamilyResMap (for mapping and understanding purpose) tables to the To Scenario (you select the To Scenario in the Scenario field at the top of the process page). These published results help Enterprise Supply Planning (when you rerun the Calculate Master Plan process after the publish process) to respect the Optimize Production Changeover process output.

The Publish Optimal Production Changeover process performs the following tasks to help Enterprise Supply Planning respect the output of the Optimize Production Changeover process:

- l Creates new production capacity calendars with the &lt;simulation name&gt;\_&lt;original resource&gt;\_ &lt;production family&gt; convention and assigns them to the new resource (same name as the new calendar).
- l Creates new resources in the Res table with the &lt;simulation name&gt;\_&lt;original resource&gt;\_ &lt;production family&gt; convention and maps them to the original resource in the ProductionFamilyResMap table.
- l Deletes all calendar capacity starting from the Start Date until the Duration you specify in the Publish Optimal Production Changeover process page and inserts new calendar capacity based on the production family loaded on the specific date by creating new rows in the CalData table.
- l Sets CalData:Eff (for a particular production family) from ProductionFamilyLoad: StartDate until the duration for which the production family is run.

- l Sets CalData:Avail to ProductionFamilyLoad: AllocCap where ProductionFamilyLoad: AllocCap on the Start Date is the maximum capacity of the resource in the bucket minus changeover capacity loss if any. It also sets Avail to 0 for that particular production family after the end of loading.
- l Sets CalData:Opt to 6 (that is, available).
- l Inserts changeover loss records in RESLOADDETAIL.

