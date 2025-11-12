## 2.656 Algorithm

You can select one or more of the algorithms listed here to run with the Build Transportation Loads process:

- l Point to point RecShip prioritization: With this option selected, the Build Transportation Loads process does not build loads. It allows you to prioritize the recommended shipments in standalone mode and populates the priority numbers in RecShip:Priority. The recommended shipments that exist between a source and a destination are prioritized together.
- l Multi pickup RecShip prioritization: With this option selected, the Build Transportation Loads process does not build loads. It allows you to prioritize the recommended shipments in standalone mode and it populates the priority numbers in RecShip:Priority. Furthermore, the recommended shipments that exist between multiple sources and a destination, but belong to the same lane group, are prioritized together.
- l Point to point load builder: With this option selected, the Build Transportation Loads process builds vehicle loads using recommended shipments that exist between a source and destination.
- l Multi pickup load builder: With this option selected, the Build Transportation Loads process builds vehicle loads using recommended shipments that exist between multiple sources and a destination, but belong to the same lane group as defined in the LaneGroup table.

