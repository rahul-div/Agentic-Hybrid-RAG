## 2.663 Available to ship date relaxation

Specify whether the process should follow the availability period in RecShip:AvailToShipDate or use a different availability period.

- l None: Select this option if you do not want to model a relaxation period for the available-to-ship date (RecShip:AvailToShipDate) during load building.
- l Truncate HH:MM: Select this option to truncate the time frame of the AvailToShipDate of a recommended shipment in Hours and Minutes.

Note : Truncation is applicable only during the criteria check logic for building loads.

- l BufferLeadTime: Select this option to specify the relaxation period on the available-to-ship date of a recommended shipment. Specify the BufferLeadTime duration in the Duration field in days, hours, or minutes, for example: 2D.

