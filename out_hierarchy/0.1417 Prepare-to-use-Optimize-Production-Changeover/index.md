## 0.1417 Prepare to use Optimize Production Changeover

This section contains information on the steps involved in running the Optimize Production Changeover Plan process.

1. Define the parameters related to the production family in the ProductionFamily table.
2. Define the production family to which the SKUs are associated in the ProductionStep table.
3. Define the LookAheadDur for each SKU in the SKUPlanningParam table.
4. Define the capacity loss parameters in the ProductionFamilyChgOver table.
5. Run the Calculate Master Plan process to generate load details on the Resources in the ResLoadDetail table.

The following additional parameters are required to use Optimize Production Changeover using Perishable items:

- l Define the item as perishable in item table with PerishableSw as 1.
- l Define the SKUs in SKUPerishableParam table defining MSL and SLD.

Production Family

OPC process will check if the item is perishable and has valid MSL and SLD defined based on which the DmdExpdate will be calculated and populated in Plan Order and ResLoadDetail table.

Production Step

Res

ResLoad Detail

<!-- image -->

Run the Optimize Production Changeover process

The Optimize Production Changeover process can be run in Evaluate and Optimize modes.

