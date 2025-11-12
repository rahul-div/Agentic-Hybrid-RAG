## 2.1539 Step C: Get and classify recommended shipments

In this step, the algorithm retrieves the recommended shipments that must be processed and classifies them as either Must Go or look-ahead (see MustGo recommended shipments and Look-ahead recommended shipments.

The system retrieves recommended shipments for processing, as follows:

1. Retrieves all records from the user-defined Sourcing list that have a current transportation mode and current lane group.
2. For each of these Sourcing records, retrieves all recommended shipments that correspond to this sourcing.
3. Classifies each recommended shipment as either Must Go or look-ahead. Any recommended shipments that are neither Must Go nor look-ahead are discarded from the list.

