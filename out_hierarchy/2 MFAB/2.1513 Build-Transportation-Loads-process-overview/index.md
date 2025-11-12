## 2.1513 Build Transportation Loads process overview

The Build Transportation Loads process always sorts recommended shipments based on certain attributes enforced by the algorithm, such as whether a recommended shipment MustGo and its departure date. However, you can also specify prioritization criteria ahead of time using the Create Recommended Shipment Prioritization Strategies page to create your own prioritization strategies.

You must run the Build Transportation Loads process in one of the following prioritization modes:

- l Mode 1: Prioritize only. In prioritize only (or standalone) mode, you can prioritize recommended shipments without running the main load building algorithm.
- l Mode 2: Prioritize and build loads. In this mode, both prioritization and load building are run together, and vehicle loads and vehicle loads lines are created.

You must further configure the Build Transportation Loads process based on lane (a source/destination/transportation mode combination associated with a recommended shipment) details to either:

- l Build loads using recommended shipments that exist between a source and a destination (Use the Point-to-Point Load Builder feature)
- l Build loads using recommended shipments that exist between multiple sources and a destination, but belong to the same lane group (see Use the Multi Pick Up Load Builder feature).

The process of prioritizing and building transportation loads proceeds as follows:

1. Run the Generate Master Plan (MAP), Generate Master Plan (LpOpt), or Calculate Master Plan process.
2. Define prioritization strategies for sorting and prioritizing recommended shipments. See Create Recommended Shipment Prioritization Strategies page.
3. Run the Build Transportation Loads process with one of the following options selected. See Build Transportation Loads process.
4. l Point-to-point recommended shipment prioritization: Recommended shipments that exist between a source and destination are prioritized together in standalone mode.
5. l Multi-pickup recommended shipment prioritization: Recommended shipments that exist between multiple sources and a destination, but belong to the same lane group are prioritized together in standalone mode.

- l Point-to-point load builder: Vehicle loads are built using recommended shipments that exist between a source and destination.
- l Multi-pickup load builder: Vehicle loads are built using recommended shipments that exist between multiple sources and a destination but belong to the same lane group.
4. Build Transportation Loads prioritizes recommended shipments according to the options set in Step 3.
5. If you selected one of the options to prioritize recommended shipments in standalone mode, the process stops.
6. If you select an option to prioritize recommended shipments and to build loads, go to Step 5.
7. Build Transportation Loads builds loads with recommended shipments for which either the Pointto-point load builder or Multi-pickup load builder option was selected.
8. Review and revise these loads using the Load Manager tool. See Manage multi-pickup vehicle loads and Load Manager page.

Dunla transportation Louus process

Create RecShips using

Generete Master Plan

(MAP/LPOpt) or

Caluculate Master Plan

