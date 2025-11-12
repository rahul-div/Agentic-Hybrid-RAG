## 0.1415 Notes :

- l The OPC process does not support the data model where the parent and subordinate SKUs use the same critical Resources.
- l The Color column is populated in the ProductionFamily table, for the production families that use the critical resource included in the search for running the OPC process. These colors represent the families under the Family Projections tab in the details view of the MP Workbench after the publish OPC process.

The following describes a typical business process to utilize OPC, manufacturing planning, and manufacturing scheduling:

1. Run Enterprise Supply Planning : This first run of Enterprise Supply Planning is done without any production family constraints. This run of Enterprise Supply Planning computes a load date for each order based on material and resource capacity constraints.
2. Run Optimize Production Changeover : This process utilizes the load dates computed in step 1 to influence the sequence of production families.
3. Run Publish Optimal Production Changeover : This process publishes the results of the OPC process to Enterprise Supply Planning.
4. Run Enterprise Supply Planning : This second run of Enterprise Supply Planning is done with the production family constraints computed in step 2.

5. Run Sequencing : Use Sequencing to do the manufacturing scheduling for the first part of the master plan computed in step 3.

