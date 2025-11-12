## 0.1325 Resolve WIP Infeasibility

The WIP Infeasibility is a situation where WIP for the intermediate buffers is missing in the supply model and Finished Good (FG). Intermediate buffers are not able to peg upstream supply even when there are enough Raw Supply and resources available for the WIP Planning.

To enable this functionality, update the SOLVE\_WIP\_INFEASIBILITY property in the SRE\_NODE\_CONFIG\_ PROPS table for the node configuration that is used to start the SPARQ. For more information, see SOLVE\_WIP\_INFEASIBILITY.

WIP Planning Use Case

Consider a Paper Model Supply Chain where FG is produced at a plant with Primary and Alternate production methods attached to the plant. The incoming Firm Production Order and Arrival are available at Plant and DC with ExplodeSw as 1 and Source Status as 1 .

Supply Chain considered for this use case:

<!-- image -->

