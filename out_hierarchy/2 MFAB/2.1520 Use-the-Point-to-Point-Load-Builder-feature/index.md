## 2.1520 Use the Point-to-Point Load Builder feature

The Point-to-Point Load Builder feature builds loads based on a data search of valid source/destination pairs. Each distinct source/destination pair is a separate load building problem. Therefore, the description of the algorithm that follows assumes a single source/destination combination. For the purposes of this discussion, the source and destination corresponding to this distinct pair refers to as the current source and the current destination, respectively.

Get Classify RecShips

H

Loads Okay?

No

-Look Aheads Allowed?

No

M

Alternate Transmodes

Allowed?

No

B

Sort RecShips

GetSort Transmodes

Get RecShips for Need

D

Highest Priority Transmode

Step A: Get and classify recommended shipments

<!-- image -->

In Step A, the point-to-point load builder algorithm receives the recommended shipments that must be processed and classifies them as either a Must Go or look-ahead recommended shipment. All recommended shipments that meet the following criteria are retrieved for processing by the system:

- l RecShip:Source = Current source
- l RecShip:Dest= Current destination
- l Recommended shipment is either Must Go or look-ahead.

